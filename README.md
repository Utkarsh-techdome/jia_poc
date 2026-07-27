# JIA — AI Coding Interview Platform

JIA runs a browser-based coding interview where a candidate builds a small app by
**instructing an AI assistant** (not by typing code themselves). The candidate is
scored on *how well they drive the AI* — prompt specificity, iteration
efficiency, and whether they understood the result (including any code they fixed
by hand). Everything happens inside a proctored, branded in-browser IDE.

```
┌────────────────────────── Browser (localhost:9090) ──────────────────────────┐
│  Lobby → Setup loader → Interview (chat  |  IDE)  → Score loader → Results     │
│                                   │        │                                   │
│                          chat panel     code-server IDE (iframe, :8443)        │
└───────────────────────────────────┼────────┼─────────────────────────────────┘
                                     │ SSE    │ WebRTC/HTTP
                          ┌──────────▼────────▼──────────┐
                          │  Backend (FastAPI, :8000)     │
                          │   /chat/stream  · /ready       │
                          │   /start · /score              │
                          └──────────┬────────────────────┘
                                     │ OpenRouter (Gemma-4, tool-calling)
                                     │ docker exec + shared volume
                          ┌──────────▼────────────────────┐
                          │  JIA IDE  (code-server, Docker) │
                          │  React + Flask templates,       │
                          │  JIA Preview, native branding   │
                          └─────────────────────────────────┘
```

## What's in the system

### `backend/` — FastAPI orchestrator
| Path | Responsibility |
|---|---|
| `main.py` | Endpoints + the chat → LLM tool-calling → execute loop (streamed via SSE) |
| `llm.py` | OpenRouter (Gemma-4) client with `read_file`/`write_file`/`run_command` tools |
| `workspace_ops.py` | Write/read files in the IDE workspace, run commands (`docker exec`), auto-scaffold |
| `prompt_log.py` | Per-turn transcript log → `backend/logs/<session>.jsonl` |
| `observability.py` | AgentArgus setup — structured logging, trace spans, token/cost tracking (imported everywhere as `OBSERVABILITY`) |
| `scoring_system/` | `scoring.py` (LLM-judge + metrics + **manual-edit detection**) and `results_store.py` (results JSON) |

**Endpoints:** `/start` (register candidate), `/ready` (IDE health for the setup loader), `/chat` + `/chat/stream` (build loop), `/score` (END → judge + bundle report), `/reset`.

**Scoring** produces a `/10` score + summary from: prompt quality (LLM-as-judge), iterations, input/output tokens, and **manual edits** — if the candidate fixes AI code by hand, it's detected (diffed against what the AI wrote), described, rewarded, and shown in the report. Result → `backend/results/<session>.json` with score, metrics, full conversation, and generated code.

### `frontend/` — Next.js UI (port 9090)
Interview lifecycle: `Lobby` → `SetupScreen` (polls `/ready`) → `Interview` (chat + IDE split, streaming, END button) → scoring loader → `Results` (score card, manual-edits, conversation, generated code). White theme, animated "thinking", JIA logo.

### `ide/` — the JIA IDE (code-server in Docker)
- **Runtimes:** Node 20 + pnpm, Python 3 + pip. Only two stacks offered: **React (Vite)** and **Flask** — pre-scaffolded with deps so apps run with zero install.
- **JIA Preview** (`extensions/jia-preview/`): opens the running app as a tab *inside* the IDE (proctoring — the candidate never leaves).
- **Native branding:** product name "JIA IDE" (product.json) + JIA logo watermark (`branding/letterpress.svg`).
- `jia-new <vite-react|flask>` scaffolds a template instantly.

## Prerequisites
- Docker Desktop, Node 18+, Python 3.10+
- An **OpenRouter API key**

## Setup & run

**1. IDE** (terminal 1):
```bash
cd ide
docker compose build      # first time only
docker compose up
```

**2. Backend** (terminal 2):
```bash
cd backend
python -m venv .venv
.venv\Scripts\activate                       # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
pip install -e <path-to>/agentArgus          # observability lib (editable)
cp .env.example .env                          # add OPENROUTER_API_KEY
uvicorn main:app --port 8000                  # NOTE: port 8000, no --reload (avoids orphan-port issues)
```

**3. Frontend** (terminal 3):
```bash
cd frontend
cp .env.local.example .env.local
npm install
npm run dev
```

Open **http://localhost:9090**, enter your name, and take the interview. When you
click **End Interview**, the scoring runs and the results screen appears. To view
your running app during the interview, run it (`pnpm dev` / `python app.py`) and
use **JIA Preview** inside the IDE.

## Notes
- `backend/logs/` and `backend/results/` are runtime output (git-ignored).
- The candidate workspace is `ide/JIA/` (git-ignored; cleared fresh each session).
- Observability logs stream to the backend console (agentargus); set
  `TRACE_EXPORTER=otlp` to ship traces to Jaeger later.
