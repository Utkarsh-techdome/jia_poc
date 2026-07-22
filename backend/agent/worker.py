"""
LiveKit Agents worker — the entrypoint that runs one interview per room.

Assembles the voice pipeline (Sarvam STT + OpenRouter/Gemma LLM + Kokoro TTS)
with silero VAD and the multilingual turn detector, so backchanneling and
barge-in come for free from AgentSession's adaptive turn handling.

Per-interview flow:
  1. Load/resume the InterviewController for this room.
  2. Start AgentSession with the Interviewer agent.
  3. As the candidate's final transcripts arrive, record them into the
     controller (which owns question<->answer mapping and the follow-up gate).
  4. On every state change, persist to Redis and publish the live transcript
     to the room via data channel so the Next.js UI can render the running
     Q&A JSON.

Concurrency: LiveKit forks a process per job. We cap admission with a custom
load function so one worker won't over-accept beyond what the box can serve.

Run:  python -m agent.worker dev      (or `start` for production)
"""
from __future__ import annotations

import json
import logging
import os

from dotenv import load_dotenv

# Load env before importing anything that reads it.
load_dotenv()

from livekit import agents, rtc
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    RoomInputOptions,
    RoomOutputOptions,
    WorkerOptions,
    cli,
)
from livekit.plugins import silero

try:
    from livekit.plugins import noise_cancellation
    _NOISE_CANCELLATION = noise_cancellation.BVC()
except Exception:  # plugin optional; only works on LiveKit Cloud
    _NOISE_CANCELLATION = None

from . import session_store, transcript_store
from .controller import InterviewController, load_questions
from .interviewer import Interviewer
from .llm_config import build_llm
from .stt_config import build_stt
from .tts_config import build_tts

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("interview.worker")

# Cap number of questions (for short demos). 0/unset = all 10.
QUESTION_LIMIT = int(os.getenv("QUESTION_LIMIT", "0")) or None
MAX_CONCURRENT_JOBS = int(os.getenv("MAX_CONCURRENT_JOBS", "8"))


def prewarm(proc: JobProcess):
    """Load the VAD model once per worker process (reused across jobs)."""
    proc.userdata["vad"] = silero.VAD.load()


async def _publish_transcript(room: rtc.Room, controller: InterviewController):
    """Send the live Q&A transcript to all participants over the data channel.
    The frontend listens for topic 'transcript' and renders/exports it."""
    payload = json.dumps({
        "type": "transcript",
        "progress": controller.progress(),
        "finished": controller.is_finished(),
        "data": controller.to_transcript(),
    }).encode("utf-8")
    try:
        await room.local_participant.publish_data(payload, reliable=True, topic="transcript")
    except Exception:
        logger.exception("Failed to publish transcript to room")


async def entrypoint(ctx: JobContext):
    await ctx.connect()
    room = ctx.room
    room_name = room.name
    logger.info(f"Interview job starting for room={room_name}")

    # Candidate name may be passed as room metadata (JSON) by the token server.
    candidate_name = None
    try:
        if room.metadata:
            candidate_name = json.loads(room.metadata).get("candidate_name")
    except Exception:
        pass

    questions = load_questions(limit=QUESTION_LIMIT)

    # Resume if we have prior state for this room, else fresh.
    snapshot = await session_store.load_state(room_name)
    if snapshot:
        controller = InterviewController.restore(questions, snapshot)
        logger.info(f"Resumed interview {room_name} at question {controller.progress()}")
    else:
        controller = InterviewController(questions, candidate_name=candidate_name)

    agent = Interviewer(controller)

    async def on_state_change(ctrl: InterviewController):
        # Durable file record every turn (survives Redis being down).
        transcript_store.save_transcript(
            room_name, ctrl.to_transcript(), ended=ctrl.is_finished()
        )
        await session_store.save_state(room_name, ctrl.state_snapshot())
        await _publish_transcript(room, ctrl)
        if ctrl.is_finished():
            await session_store.clear_state(room_name)

    agent.on_state_change = on_state_change

    # Guarantee the transcript is written when the session ends for ANY reason —
    # candidate clicks "Leave", disconnects, or an error tears the session down.
    async def _persist_on_shutdown():
        logger.info(f"Session shutdown — persisting final transcript for {room_name}")
        transcript_store.save_transcript(
            room_name, controller.to_transcript(), ended=True
        )

    ctx.add_shutdown_callback(_persist_on_shutdown)

    session = AgentSession(
        stt=build_stt(),
        llm=build_llm(),
        tts=build_tts(),
        vad=ctx.proc.userdata["vad"],
        # The local multilingual turn-detector model is broken in this SDK build
        # (_EUORunnerMultilingual has no _tokenizer), so we use VAD-based
        # endpointing. Still gives natural turn-taking; a longer min delay
        # avoids cutting the candidate off mid-thought.
        turn_detection="vad",
        min_endpointing_delay=0.8,
        max_endpointing_delay=6.0,
        # Anti-stutter: without echo cancellation, the agent can hear its own
        # voice (or a brief cough/"mhm") and interrupt itself mid-sentence,
        # which reads as choppy/cutting-out speech. Require a sustained,
        # multi-word interruption before we stop Jia talking.
        min_interruption_duration=0.7,
        min_interruption_words=3,
    )

    # Record the candidate's final transcript into the controller as answers.
    @session.on("user_input_transcribed")
    def _on_user_transcript(ev):
        # Interim transcripts are streamed to the UI by LiveKit automatically;
        # we only record finalized speech as the answer of record.
        if getattr(ev, "is_final", False) and ev.transcript.strip():
            controller.record_answer(ev.transcript.strip())

    # Wait for the candidate to actually join before greeting — otherwise the
    # agent speaks into an empty room and the greeting is gone before the
    # browser has subscribed to the audio track (candidate hears silence).
    logger.info(f"Waiting for a participant to join room={room_name}…")
    await ctx.wait_for_participant()
    logger.info(f"Participant joined room={room_name}; starting session")

    # Background voice cancellation removes the agent's own voice (and room
    # noise) from the candidate's mic — the main cause of the agent stuttering
    # / cutting itself off when there's no hardware echo cancellation.
    input_opts = RoomInputOptions()
    if _NOISE_CANCELLATION is not None:
        input_opts = RoomInputOptions(noise_cancellation=_NOISE_CANCELLATION)
        logger.info("Background voice cancellation (BVC) enabled")

    await session.start(
        agent=agent,
        room=room,
        room_input_options=input_opts,
        # Explicitly publish the agent's audio AND forward its spoken text as
        # room transcription, so the browser both hears Jia and can render the
        # question text via useVoiceAssistant().agentTranscriptions.
        room_output_options=RoomOutputOptions(
            audio_enabled=True,
            transcription_enabled=True,
            sync_transcription=True,
        ),
    )
    logger.info(f"Interview session started for room={room_name}")

    # Push the initial transcript so the UI leaves "Starting…" and shows Q1.
    await _publish_transcript(room, controller)


def _load_fnc(worker) -> float:
    """Cap concurrency by active job count so one worker won't over-accept."""
    try:
        active = len(worker.active_jobs)
    except Exception:
        active = 0
    return min(1.0, active / MAX_CONCURRENT_JOBS)


if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            prewarm_fnc=prewarm,
            load_fnc=_load_fnc,
            load_threshold=0.9,
            # Must match RoomAgentDispatch(agent_name=...) in token_server.py.
            agent_name="interviewer",
        )
    )
