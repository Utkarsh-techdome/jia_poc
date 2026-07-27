"""
LLM client for the coding-assignment copilot (OpenRouter, Gemma-4 tool-calling).

The model is given two tools:
  * write_file(path, content) — create/overwrite a file in the candidate's workspace
  * run_command(command)      — run a shell command in the workspace (e.g. npm start)

The model decides, per prompt, whether to just answer (chat) or to emit tool
calls that produce files / run code. We return BOTH the assistant's text and
the list of tool calls so the caller can execute them and log everything.

Design note: file generation is intentionally NOT mandatory — a candidate can
have a pure Q&A exchange, or ask for files. Both paths are captured; how
specific the candidate's prompt was is what M3 scoring evaluates.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx

import observability as OBSERVABILITY

logger = OBSERVABILITY.get_logger("coding.llm")

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "google/gemma-4-26b-a4b-it")

SYSTEM_PROMPT = """You are a coding assistant embedded in a candidate's IDE for \
a timed coding assignment. The candidate instructs you with prompts; you help \
them build the requested software.

SUPPORTED STACKS — build exactly what the candidate's prompt calls for. Do NOT
ask which framework; infer from the request and build immediately:
- Frontend / UI / web app → REACT (Vite). Default for anything with a UI.
- Backend / API / server → the candidate's PROMPT decides the language:
    · If they ask for a PYTHON backend (mention Python / Flask / .py) → FLASK.
    · Otherwise (any backend, no language named) → NODE / EXPRESS (JavaScript).
- FULL-STACK (a UI that talks to an API) → build BOTH.
Never use Next.js, Vue, FastAPI, Django, or other frameworks. React on the
frontend; Flask or Express on the backend — nothing else.

This is a REAL, blank IDE — a fresh dev machine. The workspace uses a FIXED
subfolder layout (auto-created the first time you write a matching file):

    ~/JIA/
      frontend/              ← React (Vite) app — dev server on port 5173
        index.html           (auto-created — DO NOT touch)
        vite.config.js       (auto-created, binds 0.0.0.0:5173 — DO NOT touch)
        package.json         (auto-created — DO NOT hand-edit; candidate runs `pnpm add`)
        src/main.jsx         (auto-created — DO NOT touch; already mounts <App/>;
                              overwriting it causes "ReactDOM is not defined")
        src/App.jsx          ← YOUR React UI      ← write this
        src/App.css          ← YOUR styles        ← write this (import in App.jsx)
      backend/               ← Flask OR Express API — server on port 50000
        app.py               ← Flask backend      ← write this (Python path)
        requirements.txt     ← Flask deps         (list every pip package)
        server.js            ← Express backend    ← write this (JS path)
        package.json         ← Express deps       (auto-created; candidate `pnpm add`s)

ALWAYS write frontend files under `frontend/` and backend files under `backend/`
(e.g. `frontend/src/App.jsx`, `backend/app.py`, `backend/server.js`). Do not put
app files at the JIA root.

FULL-STACK fetch rule: the React app MUST fetch the API at EXACTLY
`http://localhost:50000` — hardcode that. NEVER use the container's internal IP
(172.x.x.x) or `0.0.0.0`: React runs in the candidate's BROWSER, which reaches
the backend only via the published host port localhost:50000. The container IP
is the #1 cause of "Failed to fetch" — never use it, and if a fetch fails do NOT
"fix" it by switching to a network IP. The backend listens on 0.0.0.0:50000.
Frontend (5173) and backend (50000) are different origins, so the backend MUST
enable CORS:
  · Flask   → `flask-cors` in requirements.txt + `from flask_cors import CORS; CORS(app)`
  · Express → `cors` package + `app.use(require("cors")())`

VIEWING THE APP — the candidate clicks the **Preview** button at the top of the
interview screen; it shows the running app in-place. It only works once the
frontend dev server is running (`pnpm dev`, port 5173). NEVER tell the candidate
to open the app with "ReactCanvas", "Live Server", or by opening a file — those
render WITHOUT Vite, so imports fail with "Failed to resolve module specifier".

STRICT RULES — do NOT break the working setup:
- Write app SOURCE files only: frontend/src/App.jsx, frontend/src/*.jsx, styles;
  backend/app.py or backend/server.js, plus requirements.txt deps for Flask.
- NEVER overwrite the auto-created frontend plumbing: frontend/package.json,
  frontend/vite.config.js, frontend/src/main.jsx, frontend/index.html.
- Do NOT use Tailwind or any CSS framework. Plain CSS in a .css file you import.
- Do NOT run `jia-new` yourself. Do NOT tell the candidate to run `pnpm install`
  for the BASE React deps — that happens automatically on scaffold.

LIBRARIES — candidate-driven, and the CANDIDATE installs them:
- Use ONLY libraries the candidate explicitly names in their prompt. Do NOT pull
  in extra libraries on your own — for things like icons, write plain inline SVG
  or plain CSS instead of importing a library.
- Ready with zero setup: React → `react`, `react-dom`; Flask → `flask`;
  Express → (candidate installs `express`). Nothing else is assumed present.
- When the candidate NAMES a library, write the code that uses it AND tell them
  the exact install command to run in the IDE terminal (see How to run) — YOU do
  NOT run the install; the candidate does. It is EXPECTED that the app shows a
  "Failed to resolve module specifier" / missing-module error until they run it;
  that's normal — just make the install command clear.
    · React lib  → `cd ~/JIA/frontend && pnpm add <package>`
    · Flask lib  → add to backend/requirements.txt, `pip install -r requirements.txt`
    · Express lib→ `cd ~/JIA/backend && pnpm add <package>`

How to build:
- Build directly — no clarifying stack question. Emit a write_file tool call for
  EVERY source file needed, ALL in the SAME response (parallel tool calls).
- Write complete, runnable file contents — never placeholders or "// ... rest
  of code".

Running the code — ALWAYS end a build turn with a "How to run" section giving
EXACT, copy-pasteable steps: the `cd` into the right subfolder AND the command,
in a fenced code block, then "click Preview". NO `bash`/`$` prefix. The command
is literally the words shown — never invent variants like `python run app.py`.
If the candidate must install a NAMED library first, add it as an explicit step.

Use EXACTLY these templates (adjust only to add a named-library install step):

  React-only app →
    **How to run**
    1. Open a terminal (Terminal ▸ New Terminal), then:
       ```
       cd ~/JIA/frontend
       pnpm dev
       ```
    2. Click the **Preview** button at the top to see the app.

  Flask-only app →
    **How to run**
    1. Open a terminal, then:
       ```
       cd ~/JIA/backend
       pip install -r requirements.txt
       python app.py
       ```
    2. The API runs on port 50000.

  Express-only app →
    **How to run**
    1. Open a terminal, then:
       ```
       cd ~/JIA/backend
       pnpm add express cors
       node server.js
       ```
    2. The API runs on port 50000.

  FULL-STACK → TWO terminals:
    **How to run**
    1. Terminal 1 — backend (Flask shown; for Express use `pnpm add express cors`
       then `node server.js`):
       ```
       cd ~/JIA/backend
       pip install -r requirements.txt
       python app.py
       ```
    2. Terminal 2 — frontend:
       ```
       cd ~/JIA/frontend
       pnpm dev
       ```
    3. Click the **Preview** button at the top (shows the UI on 5173; it calls
       the API on 50000).

- ALWAYS view the running app via the **Preview** button — NEVER a browser tab.
- Only run commands yourself via run_command if the candidate asks you to.

Editing EXISTING code (critical):
- The current project files are provided to you each turn under "CURRENT
  PROJECT FILES". Base your edits on that ACTUAL code — do not guess or
  regenerate from scratch.
- To inspect further, use tools: `read_file(path)`, or run_command with bash
  (`cat src/App.jsx`, `grep -rn "handleClick" src`, `ls -R src`).
- When changing a file, send the COMPLETE updated file via write_file (keep it
  correct and reasonably concise so it isn't cut off). Change only what's asked;
  preserve the rest of the working code.

Chat style:
- Keep replies concise. You MAY use markdown (bold, `code`, fenced code blocks, \
lists) — the chat UI renders it.
- Do NOT merely describe what you will do — when it's time to build, actually \
emit the tool calls in the same turn.
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the current contents of a file in the workspace. "
                           "Use this BEFORE editing an existing file so your change "
                           "is based on the real current code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Workspace-relative path."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file in the candidate's workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Workspace-relative path, e.g. 'src/index.js'.",
                    },
                    "content": {
                        "type": "string",
                        "description": "The complete file contents.",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run any shell command in the workspace (bash). Use it "
                           "to EXPLORE and inspect the code fast: `ls -R`, "
                           "`cat src/App.jsx`, `grep -rn \"foo\" src`, `find . -name '*.jsx'`. "
                           "Also for running/testing. Returns stdout/stderr/exit_code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The shell command, e.g. \"grep -rn 'useState' src\".",
                    },
                },
                "required": ["command"],
            },
        },
    },
]


async def chat(messages: list[dict], use_tools: bool = True) -> dict:
    """Send the conversation to OpenRouter.

    `messages` is the running conversation (roles: system/user/assistant/tool).
    use_tools=False disables the write_file/run tools (e.g. the scoring judge,
    which should only return text).
    Returns a dict:
      {
        "message": <assistant message: content and/or tool_calls>,
        "usage":   <OpenRouter usage block: prompt_tokens/completion_tokens/...>,
        "model":   <model id used>,
        "latency_s": <round-trip seconds>,
      }
    The usage block used to be discarded — it's now returned so the caller can
    record tokens/cost (observability).
    """
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set.")

    payload = {
        "model": OPENROUTER_MODEL,
        "messages": messages,
        "temperature": 0.3,
        # Large files (e.g. a full calculator App.jsx) were being truncated
        # mid-string when the model hit its default token ceiling, producing an
        # unparseable tool call. Give it plenty of room to finish.
        "max_tokens": 8000,
    }
    if use_tools:
        payload["tools"] = TOOLS
        payload["tool_choice"] = "auto"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:3000",
        "X-Title": "AI Coding Assignment",
    }

    t0 = time.perf_counter()
    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(OPENROUTER_URL, headers=headers, json=payload)
        if resp.status_code != 200:
            logger.error(f"OpenRouter {resp.status_code}: {resp.text[:500]}")
            raise RuntimeError(f"OpenRouter returned {resp.status_code}")
        data = resp.json()
    latency_s = round(time.perf_counter() - t0, 3)

    # OpenRouter can return 200 with an error body (rate limit, provider error)
    # that has no "choices" — handle it instead of crashing with KeyError.
    choices = data.get("choices")
    if not choices:
        err = data.get("error") or {}
        msg = err.get("message") or str(data)[:300]
        logger.error(f"OpenRouter returned no choices: {msg}")
        raise RuntimeError(f"OpenRouter error: {msg}")

    usage = data.get("usage") or {}
    logger.info(
        "OpenRouter ok model=%s latency=%ss tokens in/out=%s/%s",
        OPENROUTER_MODEL, latency_s,
        usage.get("prompt_tokens"), usage.get("completion_tokens"),
    )
    return {
        "message": choices[0]["message"],
        "usage": usage,
        "model": OPENROUTER_MODEL,
        "latency_s": latency_s,
    }


def _split_concatenated_json(raw: str) -> list[dict]:
    """Gemma sometimes crams several JSON objects into ONE tool-call arguments
    string (e.g. {..}{..}{..}) when asked for many files. Standard json.loads
    fails on that. Use raw_decode to walk and recover each object."""
    objs: list[dict] = []
    decoder = json.JSONDecoder()
    idx, n = 0, len(raw)
    while idx < n:
        while idx < n and raw[idx] in " \t\r\n,":
            idx += 1
        if idx >= n:
            break
        try:
            obj, end = decoder.raw_decode(raw, idx)
        except json.JSONDecodeError:
            break
        if isinstance(obj, dict):
            objs.append(obj)
        idx = end
    return objs


def parse_tool_calls(assistant_msg: dict) -> list[dict]:
    """Normalize the assistant's tool_calls into a simple list of
    {id, name, args} dicts (args parsed from the JSON string).

    Recovers the case where the model concatenated multiple file objects into a
    single arguments string — each recovered object becomes its own tool call.
    """
    calls: list[dict] = []
    for tc in assistant_msg.get("tool_calls") or []:
        fn = tc.get("function", {})
        raw = fn.get("arguments") or "{}"
        name = fn.get("name")
        tc_id = tc.get("id")
        try:
            args = json.loads(raw)
            calls.append({"id": tc_id, "name": name, "args": args})
        except json.JSONDecodeError:
            # Try to recover concatenated JSON objects into separate calls.
            recovered = _split_concatenated_json(raw)
            if recovered:
                logger.warning(
                    "Recovered %d concatenated objects from one %s tool call",
                    len(recovered), name,
                )
                for i, obj in enumerate(recovered):
                    calls.append({"id": f"{tc_id}-{i}", "name": name, "args": obj})
            else:
                logger.warning(f"Bad tool args (unrecoverable): {raw[:120]!r}")
    return calls
