"""
Token server — mints LiveKit access tokens for the browser and dispatches the
interview agent to the room.

The browser cannot hold the LiveKit API secret, so it asks this endpoint for a
short-lived JWT scoped to a single room. We also set room metadata (candidate
name) which the worker reads.

Run:  uvicorn agent.token_server:app --port 8001
"""
from __future__ import annotations

import json
import os
import uuid

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from livekit import api

LIVEKIT_URL = os.getenv("LIVEKIT_URL", "")
LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY", "")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET", "")

app = FastAPI(title="Interview Token Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3030", "http://127.0.0.1:3030"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class JoinRequest(BaseModel):
    candidate_name: str | None = None
    room: str | None = None


class JoinResponse(BaseModel):
    url: str
    token: str
    room: str
    identity: str


@app.get("/health")
def health():
    return {"status": "ok", "livekit_url": LIVEKIT_URL}


@app.post("/join", response_model=JoinResponse)
def join(req: JoinRequest):
    if not (LIVEKIT_API_KEY and LIVEKIT_API_SECRET):
        raise RuntimeError("LIVEKIT_API_KEY / LIVEKIT_API_SECRET not configured.")

    room = req.room or f"interview-{uuid.uuid4().hex[:12]}"
    identity = f"candidate-{uuid.uuid4().hex[:8]}"
    metadata = json.dumps({"candidate_name": req.candidate_name or "Candidate"})

    grant = api.VideoGrants(
        room_join=True,
        room=room,
        can_publish=True,
        can_subscribe=True,
        can_publish_data=True,
    )
    token = (
        api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
        .with_identity(identity)
        .with_name(req.candidate_name or "Candidate")
        .with_grants(grant)
        .with_room_config(
            api.RoomConfiguration(
                # Auto-dispatch the interview agent into this room on join.
                agents=[api.RoomAgentDispatch(agent_name="interviewer")]
            )
        )
        .to_jwt()
    )

    return JoinResponse(url=LIVEKIT_URL, token=token, room=room, identity=identity)
