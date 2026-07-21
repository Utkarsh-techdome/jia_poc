from fastapi import WebSocket
from starlette.websockets import WebSocketState
import uuid
import json
import contextlib
from typing import Union, Literal, TypedDict
import asyncio
import os
import threading
from rtclient import (
    InputAudioTranscription,
    RTClient,
    ServerVAD,
    RTInputAudioItem,
    RTResponse,
    RTAudioContent,
)
from azure.core.credentials import AzureKeyCredential
from ...config.env import env
from services.candidate.summarize_candidate import candidate_details_summarize_interview, wait_if_preparing
from rtclient.util.id_generator import generate_id
from rtclient.models import UserMessageItem
from services.helper.realtime_interview.poc_client import POCServiceClient
import sentry_sdk
import logging
import time

from services.observability.log_context import slog
from services.observability.posthog_client import track as ph_track
from services.observability.session_registry import register_session, unregister_session
from services.helper.realtime_interview import debug_ws_registry

# Drift beyond this on the 20s keepalive tick means the event loop was
# starved elsewhere in this worker for at least that long — see
# docs/event-loop-blocking-known-issues.md.
KEEPALIVE_DRIFT_ALERT_THRESHOLD_S = 2.0

logger = logging.getLogger("AIInterviewBotLogger")

AZURE_ENDPOINT = env.AZURE_ENDPOINT
API_KEY = env.API_KEY
AZURE_DEPLOYMENT_REALTIME = env.AZURE_DEPLOYMENT_REALTIME
MODEL_REALTIME = env.MODEL_REALTIME
BACKEND = env.BACKEND
INITIALIZATION_WAIT_SECONDS = 0.1


class TextDelta(TypedDict):
    id: str
    type: Literal["text_delta"]
    delta: str


class Transcription(TypedDict):
    id: str
    type: Literal["transcription"]
    text: str


class UserMessage(TypedDict):
    id: str
    type: Literal["user_message"]
    text: str


class ControlMessage(TypedDict):
    type: Literal["control"]
    action: str
    greeting: str | None = None
    id: str | None = None
    # Sent once, on the "connected" ack, so the frontend can hold onto it and
    # offer it back as resume_session_id on a future reconnect attempt — see
    # docs/reconnect-resume-design-analysis.md.
    session_id: str | None = None


class PingMessage(TypedDict):
    type: Literal["ping"]
    ts: float | None = None


class PongMessage(TypedDict):
    type: Literal["pong"]
    ts: float | None = None


WSMessage = Union[TextDelta, Transcription, UserMessage, ControlMessage, PingMessage, PongMessage]

    
class RTSession:
    def __init__(self, websocket: WebSocket, backend: str | None, candidate_details: dict,
                 session_id: str | None = None, resume: bool = False):
        self.session_id = session_id or str(uuid.uuid4())
        # True when the caller (candidate.py) is attempting to reattach to a
        # session_id supplied by the reconnecting client, rather than minting
        # a brand-new one. Only meaningful for the POC backend today — the
        # Azure Realtime path has no resume support yet. See
        # docs/reconnect-resume-design-analysis.md.
        self._resume_requested = resume
        self.websocket = websocket
        self.candidate_details = candidate_details
        self.is_ready = False
        self.event_loop_task = None
        self._keepalive_task = None
        self._session_start_ts = time.time()
        self._turn_number = 0
        self._response_start_ts: float | None = None
        # Bidirectional liveness heartbeat — see _keepalive_loop and
        # handle_text_message. Distinguishes "client/network went quiet"
        # (pong never comes back, logged via slog) from event-loop
        # starvation (which the drift check below already covers
        # independently via its own slog call).
        self._last_ping_sent_at: float | None = None
        self._last_pong_at: float | None = None
        # Convenience fields extracted once from candidate_details — set
        # before _initialize_client() so POCServiceClient can tag its own
        # latency logs with the same candidate/session identifiers.
        self._candidate_id = candidate_details.get("candidate_id")
        self._org_id = candidate_details.get("candidate_org_id")
        self.client = self._initialize_client(backend)

        register_session(self.session_id, self._candidate_id, self._org_id)
        debug_ws_registry.register(self.session_id, self.websocket)

    async def __aenter__(self):
        # If this raises, __aexit__ is never called (per async-with semantics —
        # it only runs after a successful __aenter__), so unregister here
        # explicitly or register_session()'s entry from __init__ leaks forever.
        try:
            await self.client.__aenter__()
        except Exception:
            unregister_session(self.session_id)
            debug_ws_registry.unregister(self.session_id)
            raise
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        try:
            if self._keepalive_task and not self._keepalive_task.done():
                self._keepalive_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._keepalive_task
            if self.event_loop_task and not self.event_loop_task.done():
                self.event_loop_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self.event_loop_task
            await self.client.__aexit__(exc_type, exc_value, traceback)
        finally:
            unregister_session(self.session_id)
            debug_ws_registry.unregister(self.session_id)

    def _get_backend_mode(self) -> str:
        """Which env var decides local vs azure. Subclasses (e.g. EWS) override
        this to use their own independent switch."""
        return env.INTERVIEW_BACKEND

    def _initialize_client(self, backend: str | None):
        backend_mode = self._get_backend_mode()
        if backend_mode == "local":
            return POCServiceClient(
                env.POC_SERVICE_URL,
                session_id=self.session_id,
                candidate_id=self._candidate_id,
            )
        if backend_mode == "azure":
            return RTClient(
                url=AZURE_ENDPOINT,
                key_credential=AzureKeyCredential(API_KEY),
                azure_deployment=AZURE_DEPLOYMENT_REALTIME,
            )
        return RTClient(
            key_credential=AzureKeyCredential(API_KEY),
            model=AZURE_DEPLOYMENT_REALTIME,
        )

    async def send(self, message: WSMessage):
        if (self.websocket.client_state != WebSocketState.CONNECTED or
                self.websocket.application_state != WebSocketState.CONNECTED):
            return
        await self.websocket.send_json(message)

    async def send_binary(self, message: bytes):
        if (self.websocket.client_state != WebSocketState.CONNECTED or
                self.websocket.application_state != WebSocketState.CONNECTED):
            return
        await self.websocket.send_bytes(message)

    async def initialize(self):
        try:
            candidate_id = self._candidate_id
            await wait_if_preparing(candidate_id)
            content = await candidate_details_summarize_interview(
                self.candidate_details,
                poc_mode=isinstance(self.client, POCServiceClient),
            )
            # POC mode returns a dict with prompt + ordered question list.
            # Azure path returns a plain string.
            poc_questions: list[str] = []
            if isinstance(content, dict):
                poc_questions = content.get("questions", [])
                content = content["prompt"]
            logger.info(f"[WS] System prompt ready for candidate {candidate_id}, length={len(content)}")
            print(f"[WS DEBUG] prompt ready candidate={candidate_id} length={len(content)}", flush=True)

            slog(logger, "info", "interview_session_started",
                 candidate_id=candidate_id, org_id=self._org_id,
                 session_id=self.session_id, prompt_length=len(content))
            ph_track("interview_session_started", candidate_id, {
                "session_id": self.session_id,
                "org_id": self._org_id,
            })

            _greeting_text = "Let's begin the interview. Can you please introduce yourself?"

            if isinstance(self.client, POCServiceClient):
                if self._resume_requested:
                    await self.client.resume(
                        system_prompt=content,
                        greeting=_greeting_text,
                        questions=poc_questions,
                    )
                else:
                    await self.client.connect(
                        system_prompt=content,
                        greeting=_greeting_text,
                        questions=poc_questions,
                    )
            else:
                await self.client.configure(
                    instructions=content,
                    modalities={"text", "audio"},
                    voice="coral",
                    input_audio_format="pcm16",
                    input_audio_transcription=InputAudioTranscription(model="whisper-1"),
                    turn_detection=ServerVAD(
                        type="server_vad",
                        prefix_padding_ms=300,
                        silence_duration_ms=2000,
                        threshold=0.7
                    ),
                    temperature=0.75,
                )

            if isinstance(self.client, POCServiceClient):
                # POC delivers the greeting via TTS audio + text_delta — omit the
                # greeting field here so the frontend doesn't pre-populate it.
                await self.send({"type": "control", "action": "connected", "session_id": self.session_id})
            else:
                greeting: ControlMessage = {
                    "type": "control",
                    "action": "connected",
                    "greeting": _greeting_text,
                    "session_id": self.session_id,
                }
                await self.send(greeting)

            # Start event loop and keepalive BEFORE marking as ready
            self.event_loop_task = asyncio.create_task(self.start_event_loop())
            self._keepalive_task = asyncio.create_task(self._keepalive_loop())

            # Mark as ready AFTER everything is configured
            self.is_ready = True

        except Exception as e:
            logger.error(f"[WS] initialize() FAILED for candidate {self._candidate_id}: {type(e).__name__}: {e}")
            print(f"[WS DEBUG] initialize FAILED candidate={self._candidate_id} error={type(e).__name__}: {e}", flush=True)
            slog(logger, "error", "interview_session_init_failed",
                 candidate_id=self._candidate_id, org_id=self._org_id,
                 session_id=self.session_id, error_type=type(e).__name__, error=str(e))
            ph_track("interview_session_failed", self._candidate_id, {
                "session_id": self.session_id,
                "org_id": self._org_id,
                "error_type": type(e).__name__,
            })
            sentry_sdk.set_tag("feature", "realtime_interview_session_init")
            sentry_sdk.set_context("candidate_details", self.candidate_details)
            sentry_sdk.capture_exception(e)
            raise

    async def handle_binary_message(self, message: bytes):
        # Wait until initialization is complete
        if not self.is_ready:
            await asyncio.sleep(INITIALIZATION_WAIT_SECONDS)
            return  # Discard early audio packets
        
        try:
            await self.client.send_audio(message)
        except Exception as e:
            sentry_sdk.set_tag("feature", "realtime_interview_session")
            sentry_sdk.set_context("candidate_details", self.candidate_details)
            sentry_sdk.capture_exception(e)
            raise

    async def handle_text_message(self, message: str):
        try:
            parsed: WSMessage = json.loads(message)
        except (json.JSONDecodeError, TypeError):
            return

        msg_type = parsed.get("type")

        # Liveness handshake — handled regardless of self.is_ready (works
        # during the initialization window too) and kept out of the
        # exception-wrapped LLM-turn logic below, since these two branches
        # can't meaningfully fail the way a client-driven turn can.
        if msg_type == "pong":
            self._last_pong_at = time.monotonic()
            rtt = self._last_pong_at - (self._last_ping_sent_at or self._last_pong_at)
            slog(logger, "info", "pong_received",
                 candidate_id=self._candidate_id, org_id=self._org_id,
                 session_id=self.session_id, rtt_s=round(rtt, 3))
            return
        if msg_type == "ping":
            # Client-driven heartbeat (mirrors our own ping toward it) — both
            # ends logged via slog so this is queryable in Azure Logs after
            # the fact, not just visible in the candidate's own browser console.
            slog(logger, "info", "client_ping_received",
                 candidate_id=self._candidate_id, org_id=self._org_id,
                 session_id=self.session_id, client_ts=parsed.get("ts"))
            await self.send({"type": "pong", "ts": parsed.get("ts")})
            slog(logger, "info", "backend_pong_sent",
                 candidate_id=self._candidate_id, org_id=self._org_id,
                 session_id=self.session_id)
            return

        if not self.is_ready:
            return

        try:
            if parsed["type"] == "user_message":
                if isinstance(self.client, POCServiceClient):
                    return  # POC backend does not accept text-only turns
                item = UserMessageItem(
                    type="message",
                    role="user",
                    content=[{"type": "input_text", "text": parsed["text"]}],
                    id=generate_id("item"),
                )
                await self.client.send_item(item)
                await self.client.generate_response()
        except Exception as e:
            sentry_sdk.set_tag("feature", "realtime_interview_session")
            sentry_sdk.set_context("candidate_details", self.candidate_details)
            sentry_sdk.capture_exception(e)
            raise

    async def handle_text_content(self, content):
        try:
            content_id = f"{content.item_id}-{content.content_index}"
            async for text in content.text_chunks():
                delta_message: TextDelta = {
                    "id": content_id,
                    "type": "text_delta",
                    "delta": text,
                }
                await self.send(delta_message)

            await self.send(
                {"type": "control", "action": "text_done", "id": content_id}
            )
        except Exception as e:
            sentry_sdk.set_tag("feature", "realtime_interview_session")
            sentry_sdk.set_context("candidate_details", self.candidate_details)
            sentry_sdk.capture_exception(e)
            raise

    async def handle_audio_content(self, content: RTAudioContent):
        async def handle_audio_chunks():
            async for chunk in content.audio_chunks():
                await self.send_binary(chunk)

        async def handle_audio_transcript():
            content_id = f"{content.item_id}-{content.content_index}"
            async for chunk in content.transcript_chunks():
                await self.send(
                    {"id": content_id, "type": "text_delta", "delta": chunk}
                )
            await self.send(
                {"type": "control", "action": "text_done", "id": content_id}
            )

        try:
            await asyncio.gather(handle_audio_chunks(), handle_audio_transcript())
        except Exception as e:
            sentry_sdk.set_tag("feature", "realtime_interview_session")
            sentry_sdk.set_context("candidate_details", self.candidate_details)
            sentry_sdk.capture_exception(e)
            raise

    async def handle_response(self, event: RTResponse):
        response_start = time.time()
        try:
            async for item in event:
                if item.type == "message":
                    async for content in item:
                        if content.type == "text":
                            await self.handle_text_content(content)
                        elif content.type == "audio":
                            await self.handle_audio_content(content)

            latency_ms = round((time.time() - response_start) * 1000)
            slog(logger, "info", "ai_response_completed",
                 candidate_id=self._candidate_id, org_id=self._org_id,
                 session_id=self.session_id, turn_number=self._turn_number,
                 latency_ms=latency_ms)
        except Exception as e:
            sentry_sdk.set_tag("feature", "realtime_interview_session")
            sentry_sdk.set_context("candidate_details", self.candidate_details)
            sentry_sdk.capture_exception(e)
            raise

    async def handle_input_audio(self, event: RTInputAudioItem):
        try:
            # VAD fired — user started speaking (may interrupt AI mid-speech)
            self._turn_number += 1
            slog(logger, "info", "vad_speech_started",
                 candidate_id=self._candidate_id, org_id=self._org_id,
                 session_id=self.session_id, turn_number=self._turn_number)

            await self.send({"type": "control", "action": "speech_started"})
            await event

            transcript_text = event.transcript or ""
            transcription: Transcription = {
                "id": event.id,
                "type": "transcription",
                "text": transcript_text,
            }
            await self.send(transcription)

            slog(logger, "info", "transcript_final",
                 candidate_id=self._candidate_id, org_id=self._org_id,
                 session_id=self.session_id, turn_number=self._turn_number,
                 text_length=len(transcript_text))
        except Exception as e:
            sentry_sdk.set_tag("feature", "realtime_interview_session")
            sentry_sdk.set_context("candidate_details", self.candidate_details)
            sentry_sdk.capture_exception(e)
            raise

    async def _keepalive_loop(self):
        """Send a WebSocket ping every 20 seconds to prevent idle TCP drops.

        Also measures drift on the sleep(20) tick: if it comes back late,
        this worker's event loop was starved by something else — a
        synchronous call elsewhere that never yielded — for at least that
        long. See docs/event-loop-blocking-known-issues.md.
        """
        loop = asyncio.get_running_loop()
        try:
            while True:
                scheduled_at = loop.time()
                await asyncio.sleep(20)
                drift = (loop.time() - scheduled_at) - 20

                if drift > KEEPALIVE_DRIFT_ALERT_THRESHOLD_S:
                    # Log only — no sentry_sdk.capture_message() here on purpose.
                    # event_loop_lag_watchdog (event_loop_watchdog.py) alerts on
                    # a lower threshold (1.0s vs this check's 2.0s) and runs
                    # independently of any session, so anything that trips this
                    # drift check has already paged via the watchdog. This log
                    # exists purely for per-candidate attribution (top-level
                    # candidate_id/session_id fields, directly filterable) —
                    # do not re-add a Sentry call here, it would just duplicate
                    # the watchdog's alert for the same incident.
                    slog(logger, "warning", "event_loop_starved",
                         candidate_id=self._candidate_id, org_id=self._org_id,
                         session_id=self.session_id, pid=os.getpid(),
                         thread_id=threading.get_ident(), loop_id=id(loop),
                         expected_interval_s=20, drift_s=round(drift, 2))

                if (self.websocket.client_state != WebSocketState.CONNECTED or
                        self.websocket.application_state != WebSocketState.CONNECTED):
                    break

                # If the previous ping never got a pong back, the client, its
                # network, or a proxy in between is the suspect — distinct
                # from event-loop starvation, which the drift check above
                # already covers independently.
                now = time.monotonic()
                if self._last_ping_sent_at is not None and (
                    self._last_pong_at is None or self._last_pong_at < self._last_ping_sent_at
                ):
                    slog(logger, "warning", "client_pong_missed",
                         candidate_id=self._candidate_id, org_id=self._org_id,
                         session_id=self.session_id, pid=os.getpid(),
                         since_last_ping_s=round(now - self._last_ping_sent_at, 2))

                self._last_ping_sent_at = now
                await self.websocket.send_json({"type": "ping"})
        except asyncio.CancelledError:
            pass
        except Exception:
            pass

    async def start_event_loop(self):
        try:
            if isinstance(self.client, POCServiceClient):
                await self.client.run(on_text=self.send, on_binary=self.send_binary)
            else:
                async for event in self.client.events():
                    if event.type == "response":
                        await self.handle_response(event)
                    elif event.type == "input_audio":
                        await self.handle_input_audio(event)
                    elif event.type == "error":
                        slog(logger, "error", "session_error_event",
                             candidate_id=self._candidate_id, org_id=self._org_id,
                             session_id=self.session_id,
                             error_code=getattr(event, "code", None),
                             error_message=getattr(event, "message", str(event)))
                        sentry_sdk.set_tag("feature", "realtime_interview_session_error_event")
                        sentry_sdk.set_context("candidate_details", self.candidate_details)
                        sentry_sdk.capture_message(
                            f"RT session error event for candidate {self._candidate_id}",
                            level="error",
                        )

            await self.send({"type": "control", "action": "session_ended"})

            duration_ms = round((time.time() - self._session_start_ts) * 1000)
            slog(logger, "info", "interview_session_ended",
                 candidate_id=self._candidate_id, org_id=self._org_id,
                 session_id=self.session_id, duration_ms=duration_ms,
                 total_turns=self._turn_number, end_reason="normal")
            ph_track("interview_session_ended", self._candidate_id, {
                "session_id": self.session_id,
                "org_id": self._org_id,
                "duration_ms": duration_ms,
                "total_turns": self._turn_number,
                "end_reason": "normal",
            })
        except Exception as e:
            duration_ms = round((time.time() - self._session_start_ts) * 1000)
            slog(logger, "error", "interview_session_ended",
                 candidate_id=self._candidate_id, org_id=self._org_id,
                 session_id=self.session_id, duration_ms=duration_ms,
                 total_turns=self._turn_number, end_reason="error",
                 error_type=type(e).__name__, error=str(e))
            ph_track("interview_session_ended", self._candidate_id, {
                "session_id": self.session_id,
                "org_id": self._org_id,
                "duration_ms": duration_ms,
                "total_turns": self._turn_number,
                "end_reason": "error",
                "error_type": type(e).__name__,
            })
            sentry_sdk.set_tag("feature", "realtime_interview_session")
            sentry_sdk.set_context("candidate_details", self.candidate_details)
            sentry_sdk.capture_exception(e)

            if (self.websocket.client_state == WebSocketState.CONNECTED and
                    self.websocket.application_state == WebSocketState.CONNECTED):
                await self.websocket.close(code=1011)
