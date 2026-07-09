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
import tavus
import musetalk_bridge
import wav2lip_bridge
from prompts import build_messages

AVATAR_MODE = os.getenv("AVATAR_MODE", "svg").lower()
VIDEO_AVATAR_BRIDGES = {"musetalk": musetalk_bridge, "wav2lip": wav2lip_bridge}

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
    logger.info(f"Avatar mode: {AVATAR_MODE}")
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

    payload = wav_bytes
    bridge = VIDEO_AVATAR_BRIDGES.get(AVATAR_MODE)
    if bridge:
        t1 = time.perf_counter()
        video_bytes = await bridge.generate_video(wav_bytes)
        if not video_bytes:
            logger.warning(f"{AVATAR_MODE} render failed for: {sentence[:60]!r}")
            return
        dt2 = (time.perf_counter() - t1) * 1000
        logger.info(f"{AVATAR_MODE} '{sentence[:40]}...' -> {len(video_bytes)} bytes in {dt2:.0f}ms")
        payload = video_bytes

    # Serialize sends: concurrent TTS tasks must not interleave frames on the socket.
    async with send_lock:
        if await _safe_send_text(ws, {"type": "tts_chunk_start", "text": sentence}):
            await _safe_send_bytes(ws, payload)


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


@app.websocket("/ws")
async def interview_socket(ws: WebSocket):
    await ws.accept()
    logger.info("Client connected.")

    session = InterviewSession()
    pending_audio = None

    # Wait for the frontend's explicit {"type":"start"} — sent when the user
    # clicks the mic button — before doing anything else. This is what gates
    # the greeting (and, in Tavus mode, conversation creation) behind that
    # click instead of firing automatically as soon as the socket opens.
    first_msg = await ws.receive()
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
            except json.JSONDecodeError:
                pass
        elif "bytes" in first_msg and first_msg["bytes"]:
            pending_audio = first_msg["bytes"]

    if AVATAR_MODE == "tavus":
        conv = await tavus.create_conversation()
        if conv and conv.get("conversation_url"):
            session.tavus_conversation_id = conv["conversation_id"]
            await _safe_send_text(ws, {
                "type": "tavus_ready",
                "conversation_url": conv["conversation_url"],
            })
    elif AVATAR_MODE in VIDEO_AVATAR_BRIDGES:
        # No handshake needed (no external service) — just tell the frontend
        # to route incoming binary frames to the video player instead of the
        # WAV audio player. First render will be slow (worker cold start +
        # one-time avatar/face preparation happen lazily on the first sentence).
        await _safe_send_text(ws, {"type": "video_avatar_ready"})

    session.history.append({"role": "assistant", "content": session.greeting})
    await _safe_send_text(ws, {"type": "ai_text", "text": session.greeting})
    await _synthesize_and_send(ws, session.greeting, session.send_lock)
    await _safe_send_text(ws, {"type": "turn_end"})

    async def _handle_audio(audio_bytes: bytes):
        logger.info(f"Received {len(audio_bytes)} bytes of user audio")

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

        if session.is_complete():
            await _safe_send_text(ws, {"type": "interview_complete"})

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
    finally:
        if session.tavus_conversation_id:
            await tavus.end_conversation(session.tavus_conversation_id)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=False,
    )
