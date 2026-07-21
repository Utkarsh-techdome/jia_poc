import json
import logging
import time
import uuid
from typing import Callable, Awaitable, Optional

import sentry_sdk
import websockets
import websockets.exceptions

from services.observability.log_context import slog

logger = logging.getLogger("AIInterviewBotLogger")

# How long the POC microservice (Whisper + OpenRouter + Kokoro, on a separate
# machine) can take to produce its first response after we forward a
# candidate utterance before we flag it as an upstream stall. This is a
# different failure mode from JIA-backend event-loop starvation: waiting
# here is a legitimate `await` on network I/O that never blocks our own
# loop, so it needs its own signal rather than relying on the loop-lag
# watchdog to catch it.
POC_RESPONSE_LATENCY_ALERT_THRESHOLD_S = 10.0

# jia_poc runs as a single process (no worker pool) handling every candidate
# on one event loop — a CPU-heavy Whisper/Kokoro turn for one candidate can
# genuinely delay how quickly it accepts a *different* candidate's new WS
# handshake, on top of whatever jitter the Tailscale hop between machines
# adds. 5s was seen to fail spuriously under exactly this kind of transient
# load even while the service was otherwise healthy — widened for headroom.
POC_WS_OPEN_TIMEOUT_S = 15.0


class POCServiceClient:
    """
    Proxy adapter connecting JIA backend to the POC AI interview microservice.

    The POC backend runs on a separate machine and exposes a single WebSocket
    endpoint.  This client:
      1. Connects to that endpoint and sends the session config (start message).
      2. Forwards WebM/Ogg audio blobs from the JIA frontend.
      3. Translates POC protocol messages into JIA frontend protocol and delivers
         them via on_text / on_binary callbacks supplied by RTSession.
    """

    def __init__(self, poc_ws_url: str, session_id: str | None = None, candidate_id=None):
        self._url = poc_ws_url
        self._ws: Optional[websockets.WebSocketClientProtocol] = None
        self._session_id = session_id
        self._candidate_id = candidate_id
        # Set on send_audio(), cleared on the next message received from POC —
        # measures round-trip latency per turn, not raw inter-message gaps,
        # so candidate silence (nothing sent yet) never reads as a POC stall.
        self._audio_sent_ts: float | None = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None

    async def connect(
        self,
        system_prompt: str,
        greeting: str,
        questions: list[str] | None = None,
    ) -> None:
        """Open WS to POC and send session config. Must be called before run()."""
        self._ws = await websockets.connect(self._url, open_timeout=POC_WS_OPEN_TIMEOUT_S)
        await self._ws.send(json.dumps({
            "type": "start",
            "system_prompt": system_prompt,
            "greeting": greeting,
            "questions": questions or [],
            # Lets the POC service key its own Redis-backed session-state
            # persistence to the same session_id used throughout the JIA
            # backend (RTSession, slog, session_registry) — see
            # docs/reconnect-resume-design-analysis.md. Absent for any
            # caller other than RTSession (e.g. the PoC's own standalone
            # frontend), in which case the POC service simply skips
            # persistence.
            "session_id": self._session_id,
            "candidate_id": self._candidate_id,
        }))
        logger.info(
            f"[POC] Connected to {self._url}, sent start message "
            f"({len(questions or [])} questions)"
        )

    async def resume(
        self,
        system_prompt: str,
        greeting: str,
        questions: list[str] | None = None,
    ) -> None:
        """Attempt to resume a previous session after a dropped connection
        (docs/reconnect-resume-design-analysis.md). Same wire shape as
        connect(), but type='resume' — the POC service decides whether
        persisted state actually exists for this session_id; if not, it
        transparently falls back to starting fresh using the same
        system_prompt/greeting/questions carried here as a fallback, and
        reports which happened via the resume_result message (see run()).
        """
        self._ws = await websockets.connect(self._url, open_timeout=POC_WS_OPEN_TIMEOUT_S)
        await self._ws.send(json.dumps({
            "type": "resume",
            "system_prompt": system_prompt,
            "greeting": greeting,
            "questions": questions or [],
            "session_id": self._session_id,
            "candidate_id": self._candidate_id,
        }))
        logger.info(
            f"[POC] Connected to {self._url}, sent resume message "
            f"for session_id={self._session_id}"
        )

    async def send_audio(self, audio_bytes: bytes) -> None:
        """Forward a WebM/Ogg utterance blob to the POC service."""
        if self._ws is None:
            return
        self._audio_sent_ts = time.monotonic()
        await self._ws.send(audio_bytes)

    def _check_response_latency(self) -> None:
        """Called on every message received from POC. If audio was sent and
        this is the first message back since then, log the round-trip time
        if it's slow enough to look like an upstream stall rather than the
        POC pipeline's normal processing time."""
        if self._audio_sent_ts is None:
            return

        latency = time.monotonic() - self._audio_sent_ts
        self._audio_sent_ts = None  # only measure time-to-first-response per turn

        if latency > POC_RESPONSE_LATENCY_ALERT_THRESHOLD_S:
            slog(logger, "warning", "poc_service_slow_response",
                 candidate_id=self._candidate_id, session_id=self._session_id,
                 latency_s=round(latency, 2),
                 threshold_s=POC_RESPONSE_LATENCY_ALERT_THRESHOLD_S)
            sentry_sdk.capture_message(
                f"POC service took {latency:.1f}s to respond "
                f"(session_id={self._session_id}, candidate_id={self._candidate_id})",
                level="warning",
            )

    async def run(
        self,
        on_text: Callable[[dict], Awaitable[None]],
        on_binary: Callable[[bytes], Awaitable[None]],
    ) -> None:
        """
        Consume POC WebSocket messages and translate them to JIA frontend protocol.

        POC → JIA translation:
          ai_text          → (ignored — text arrives per-sentence via tts_chunk_start)
          tts_chunk_start  → control.speech_started + text_delta (sentence text)
          binary WAV       → forwarded as-is
          user_text        → transcription
          ai_text_final    → control.text_done
          turn_end         → control.text_done (only if ai_text_final was absent, e.g. greeting)
          resume_result    → slog only; not forwarded to frontend (observability for
                             whether a resume() call actually found persisted state)
          error            → logger.error + Sentry warning; not forwarded to frontend
        """
        if self._ws is None:
            return

        # One stable ID per AI turn so all sentences accumulate in a single
        # frontend message rather than creating a new card per sentence.
        turn_delta_id: Optional[str] = None

        async for raw in self._ws:
            self._check_response_latency()

            if isinstance(raw, bytes):
                await on_binary(raw)
                continue

            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue

            msg_type = msg.get("type")

            if msg_type == "ai_text":
                # Only sent for the greeting turn; text arrives again via
                # tts_chunk_start, so we skip here to avoid duplication.
                pass

            elif msg_type == "tts_chunk_start":
                sentence = msg.get("text", "")
                # Reuse the same ID for the entire AI turn so the frontend
                # appends each sentence to one message instead of creating
                # a new card per sentence (which would cause text to disappear).
                if turn_delta_id is None:
                    turn_delta_id = str(uuid.uuid4())
                if sentence:
                    await on_text({"id": turn_delta_id, "type": "text_delta", "delta": sentence + " "})

            elif msg_type == "user_text":
                await on_text({
                    "id": str(uuid.uuid4()),
                    "type": "transcription",
                    "text": msg.get("text", ""),
                })

            elif msg_type == "ai_text_final":
                if turn_delta_id:
                    await on_text({
                        "type": "control",
                        "action": "text_done",
                        "id": turn_delta_id,
                    })
                turn_delta_id = None

            elif msg_type == "turn_end":
                # Greeting turn never sends ai_text_final — close it here instead.
                if turn_delta_id:
                    await on_text({
                        "type": "control",
                        "action": "text_done",
                        "id": turn_delta_id,
                    })
                turn_delta_id = None

            elif msg_type == "resume_result":
                resumed = bool(msg.get("resumed", False))
                slog(logger, "info", "poc_resume_result",
                     candidate_id=self._candidate_id, session_id=self._session_id,
                     resumed=resumed)

            elif msg_type == "error":
                err_msg = msg.get("message", "")
                logger.error(f"[POC] Service error: {err_msg}")
                sentry_sdk.capture_message(
                    f"POC service error: {err_msg}",
                    level="warning",
                )
