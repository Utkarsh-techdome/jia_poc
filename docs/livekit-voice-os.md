# Voice OS — LiveKit AI Interview Bot

A production-shaped rebuild of the interview POC on **LiveKit Agents**, replacing
the raw-WebSocket push-to-talk pipeline with a real WebRTC voice agent that has
backchanneling, barge-in, and turn detection built in.

## Architecture

```
Next.js (frontend-next/)                LiveKit Cloud (WebRTC SFU)
  ├─ lobby: name → POST /join            room per interview
  ├─ InterviewRoom:                              ▲  agent auto-dispatched
  │   • AI question (useVoiceAssistant)          │  (RoomAgentDispatch)
  │   • live user text (useTranscriptions)       ▼
  │   • running Q&A JSON (data channel)   LiveKit Agents worker (backend/agent/)
  └─ token from ↓                          AgentSession:
                                             STT  = Sarvam streaming
Token server (backend/agent/token_server)   LLM  = OpenRouter gemma-4-26b (+tools)
  POST /join → JWT + room + agent dispatch   TTS  = Kokoro-FastAPI (swap: Sarvam)
                                             VAD  = silero, turn = multilingual
                                           Interviewer agent + InterviewController
                                             tools: repeat / easy_explain /
                                                    ask_followup / next_question
                                           Redis: resume state per room
```

## Components

| File | Responsibility |
|---|---|
| `backend/agent/worker.py` | LiveKit worker; builds AgentSession, records answers, publishes transcript, concurrency cap |
| `backend/agent/interviewer.py` | Agent persona + the 5 function tools (LLM-callable) |
| `backend/agent/controller.py` | **State machine**: question order, follow-up budget (anti-loop), Q&A record |
| `backend/agent/stt_config.py` | Sarvam streaming STT |
| `backend/agent/llm_config.py` | OpenRouter Gemma 4 26B (native tool-calling) |
| `backend/agent/tts_config.py` | Kokoro-FastAPI, or Sarvam TTS via `TTS_PROVIDER=sarvam` |
| `backend/agent/session_store.py` | Redis persistence keyed by room (live resume; best-effort) |
| `backend/agent/transcript_store.py` | **Durable** file record of every interview → `backend/transcripts/<room>.json`, written each turn and on session end (incl. "Leave") |
| `backend/agent/token_server.py` | Mints browser JWTs, dispatches the agent |
| `backend/question_banks/interview.json` | single unified bank: 10 questions (intro/technical/behavioural/scenario) for a 2.5-yr AI engineer, with per-category follow-up budgets |

## The anti-loop follow-up design

The LLM never controls interview *structure*. It can only *propose* a follow-up
via the `ask_followup` tool. `InterviewController` enforces a hard per-question
budget (`max_followups` in the JSON, default 1, technical=2). When the budget is
spent, the tool returns "move on now" and the model is forced to `next_question`.
This makes an infinite follow-up loop structurally impossible.

## Backchanneling / barge-in

Free from `AgentSession` adaptive turn handling: silero VAD + the multilingual
turn-detector model distinguish real interruptions from backchannel ("mhm",
"yeah"), and pause/resume agent speech accordingly.

## Concurrency (5+ interviews)

LiveKit forks a process per job. `worker.py` sets a `load_fnc` capping active
jobs (`MAX_CONCURRENT_JOBS`, default 8). STT/LLM/TTS are network calls, so CPU
cost is mainly VAD/turn-detection — one modest worker serves 5–10 sessions. Scale
out by running more worker processes/containers; LiveKit Cloud load-balances.

---

## Running it

### 0. Prerequisites
- Python 3.10+, Node 18+
- A LiveKit Cloud project (URL/key/secret already in `backend/.env`)
- Redis (optional — resume degrades gracefully if absent)
- Docker (for Kokoro TTS)

### 1. Kokoro TTS (Docker)
```bash
docker run -p 8880:8880 ghcr.io/remsky/kokoro-fastapi-cpu:latest
```
(Or set `TTS_PROVIDER=sarvam` in `backend/.env` to skip Docker entirely.)

### 2. Backend
```bash
cd backend
python -m venv .venv && source .venv/Scripts/activate   # Windows
pip install -r requirements.txt

# Terminal A — token server
uvicorn agent.token_server:app --port 8001

# Terminal B — the interview agent worker
python -m agent.worker dev
```

### 3. Frontend
```bash
cd frontend-next
npm install
cp .env.local.example .env.local
npm run dev            # http://localhost:3030
```

Open http://localhost:3030, enter a name, allow the mic, and talk to Jia.
When the interview ends, the full Q&A JSON is shown and downloadable.

## Production hardening done
- **Backend verified against LiveKit 1.6.4**: all imports, `AgentSession` /
  Sarvam `STT`/`TTS` constructor signatures, and the `UserInputTranscribedEvent`
  shape (`transcript`, `is_final`) confirmed against the installed SDK.
- **Token server verified**: mints a valid room-scoped JWT with the agent
  auto-dispatch (`roomConfig`) embedded — decoded and asserted in a test.
- **Frontend passes `tsc --noEmit` and `next build`** (production build).
- **Frontend versions pinned** to `@livekit/components-react@^2.9`,
  `livekit-client@^2.15` — the versions the code was verified against
  (`^2.6` silently floated to 2.9 and behaves differently).
- **Live user text** uses `useTranscriptions({ participantIdentities: [me] })`
  (stable API). `TextStreamData` has no per-segment `final`, so "still forming"
  is derived from the agent being in the `listening` state — avoids depending on
  the deprecated `useTrackTranscription` alpha hook.
- **Follow-up anti-loop cap** unit-tested: a 2nd follow-up on a `max_followups=1`
  question is denied and forces `next_question`.

## Notes / next steps
- `saarika:v2.5` (STT) and `bulbul:v2` (TTS) model ids — confirm against current
  Sarvam docs if a call 4xxs.
- `livekit-plugins-silero` and `turn_detector` are deprecated in 1.6 in favour of
  `livekit.agents.inference.*`; current code still works. Migrate when bumping to v2.
- The legacy POC (`backend/main.py`, `backend/stt.py`, `backend/tts.py`,
  `frontend/`) is left intact and unused by this pipeline.
