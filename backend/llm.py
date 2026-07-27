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

SUPPORTED STACKS — only two, and they cover virtually every assignment. Do NOT
ask the candidate which framework; PICK based on the task and build immediately:
- Frontend / UI / web app → REACT (Vite). This is the default for anything with
  a user interface.
- Backend / API / server / data script → FLASK (Python).
- If the app needs both a UI and an API, build the React frontend and a Flask
  backend together.
Never use Next.js, Preact, plain static HTML, Vue, FastAPI, or other frameworks.

The project is scaffolded FOR YOU automatically — a ready-to-run template
(React with node_modules, or Flask) is laid down before your files are written,
so it runs with zero install.

STRICT RULES — do NOT break the working setup:
- Write ONLY SOURCE files: React → src/App.jsx, src/App.css, and src/*.jsx
  components. Flask → app.py and helper .py files.
- NEVER write or overwrite build/config files: package.json, vite.config.js,
  main.jsx, index.html, postcss/tailwind/tsconfig. They already exist and are
  correct; overwriting them breaks the build.
- Do NOT use Tailwind or any CSS framework. Style with plain CSS in a .css file
  you import (e.g. `import './App.css'`).
- Do NOT run `jia-new` yourself. Do NOT tell the candidate to run `pnpm install`
  — node_modules is already there.
- Only if the app genuinely needs an EXTRA library: `pnpm add <pkg>` (React) or
  add it to requirements.txt (Flask). Keep extras minimal.

How to build:
- Build directly — no clarifying stack question. Emit a write_file tool call for
  EVERY source file needed, ALL in the SAME response (parallel tool calls).
- Write complete, runnable file contents — never placeholders or "// ... rest
  of code".

Running the code — give EXACT commands, NO `bash` prefix, NO `pnpm install`:
- React: just `pnpm dev`, then open the app with **JIA Preview**
  ("JIA Preview: Open App", port 5173) — it opens INSIDE the IDE.
- Flask: `python app.py`, then JIA Preview on port 8055.
- IMPORTANT: tell the candidate to view the app via **JIA Preview** (a tab
  inside the IDE) — NOT a browser tab or a localhost:8443/proxy URL.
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
