"""
Coding-assignment backend.

Single responsibility for M2: run the chat -> tool-calling -> execute loop.

POST /chat {session, message}
  1. Append the candidate's message to the session's conversation.
  2. Ask the LLM (with write_file / run_command tools).
  3. Execute any tool calls (write files into the workspace, run commands),
     feed results back, and loop until the LLM stops calling tools.
  4. Log the whole turn and return {reply, files, runs} to the UI.

Files are written straight into the mounted code-server workspace, so they
appear in the candidate's IDE live. Every prompt is logged for M3 scoring.
"""
from __future__ import annotations

import json
import os
import re
import time
from contextlib import asynccontextmanager

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

import llm
import prompt_log
import workspace_ops
import scoring_system
# Imported after load_dotenv so it reads TRACE_EXPORTER / pricing from .env.
# Importing it also configures structured, trace-correlated logging for the app.
import observability as OBSERVABILITY

logger = OBSERVABILITY.get_logger("coding.backend")

# Per-session conversation history (in-memory for M2; swap to Redis for scale).
_SESSIONS: dict[str, list[dict]] = {}
# Lightweight per-session metadata (candidate name, etc.).
_SESSION_META: dict[str, dict] = {}
# Last content the AI WROTE per file, per session ({session: {path: content}}).
# Compared against the workspace at scoring time to detect the candidate's own
# manual edits (a positive signal — they understood + improved the code).
_AI_WRITES: dict[str, dict[str, str]] = {}
# Env-readiness timing (for the setup loader): when polling started / first ready.
_SETUP_STARTED: float | None = None
_READY_SINCE: float | None = None
MAX_TOOL_ROUNDS = 6  # cap tool-call loops so a turn can't run forever

# Build/config files in a scaffolded Vite-React project that the model must NOT
# overwrite (doing so breaks the working template — e.g. a postcss.config.js
# importing tailwind that isn't installed). Writes to these are skipped.
_PROTECTED_REACT_FILES = {
    "package.json", "package-lock.json", "pnpm-lock.yaml",
    "vite.config.js", "vite.config.ts",
    "postcss.config.js", "postcss.config.cjs",
    "tailwind.config.js", "tailwind.config.ts",
    "tsconfig.json", "tsconfig.node.json", ".babelrc",
    "src/main.jsx", "src/main.tsx", "index.html",
}

# Some OpenRouter Gemma providers leak Harmony control markers
# (<|channel|>thought<|channel|>, etc.) into content. Strip before showing.
_CONTROL_RE = re.compile(r"<\|?[a-z_]+\|?>")


def _clean(text: str) -> str:
    return re.sub(r"\s{2,}", " ", _CONTROL_RE.sub("", text or "")).strip()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=" * 60)
    logger.info("Coding-assignment backend ready.")
    logger.info(f"LLM model: {llm.OPENROUTER_MODEL}")
    logger.info(f"Workspace: {workspace_ops.WORKSPACE_DIR}")
    logger.info(f"IDE container: {workspace_ops.IDE_CONTAINER}")
    logger.info(f"Trace exporter: {os.getenv('TRACE_EXPORTER', 'console')} | "
                f"logs→ backend/logs, results→ backend/results")
    # Start every backend run with a clean workspace so a candidate never sees
    # files left over from a previous session/run.
    if os.getenv("CLEAR_WORKSPACE_ON_START", "true").lower() == "true":
        workspace_ops.clear_workspace()
    logger.info("=" * 60)
    yield


app = FastAPI(title="Coding Assignment Backend", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[os.getenv("UI_ORIGIN", "http://localhost:3000")],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    session: str
    message: str
    name: str | None = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
async def ready():
    """Is the IDE container up and answering? The frontend polls this during the
    'Setting up your environment' loader before revealing the interview.
    Logs (via agentargus) each probe and the exact moment the env becomes ready,
    with how long setup took."""
    t0 = time.perf_counter()
    probe = await workspace_ops.run_command("echo ok", timeout_s=8)
    is_ready = probe.get("exit_code") == 0
    probe_ms = round((time.perf_counter() - t0) * 1000)

    global _READY_SINCE, _SETUP_STARTED
    if _SETUP_STARTED is None:
        _SETUP_STARTED = time.time()

    if is_ready and _READY_SINCE is None:
        _READY_SINCE = time.time()
        setup_secs = round(_READY_SINCE - _SETUP_STARTED, 1)
        logger.info(
            "IDE ENV READY — container '%s' responding (probe %dms, setup took ~%ss)",
            workspace_ops.IDE_CONTAINER, probe_ms, setup_secs,
        )
    elif not is_ready:
        logger.info("IDE env not ready yet (probe %dms) — still starting…", probe_ms)

    return {"ready": is_ready, "probe_ms": probe_ms}


@app.get("/preview-status")
async def preview_status():
    """Is the candidate's frontend dev server (Vite, 5173) actually running?
    The wrapper polls this to decide whether to SHOW the Preview button. We probe
    from INSIDE the container (curl localhost:5173) because a browser-side probe
    from the :9090 origin is unreliable cross-origin. Returns {up: bool}."""
    probe = await workspace_ops.run_command(
        "curl -s -o /dev/null -w '%{http_code}' --max-time 2 http://localhost:5173/ || true",
        timeout_s=6,
    )
    code = (probe.get("stdout") or "").strip()
    up = code.startswith("2") or code.startswith("3") or code == "404"
    return {"up": up, "http": code}


class StartRequest(BaseModel):
    session: str
    name: str | None = None


@app.post("/start")
async def start(req: StartRequest):
    """Register a candidate's name for a session (called from the lobby).

    Starts the session with a CLEAN slate: fresh workspace + fresh per-session
    state (scaffold tracking, AI-write history, conversation). Without this, a
    second candidate on the same running backend would inherit the previous
    candidate's files and scaffold flags.

    CRITICAL: we PRE-SCAFFOLD the React frontend here (deterministically), so
    frontend/package.json + vite.config.js + index.html + src/main.jsx always
    exist and `pnpm dev` works BEFORE the AI writes a single line. Relying on the
    AI to trigger scaffolding by writing a .jsx was fragile — different models
    wrote files in ways that skipped it, leaving no package.json and trapping the
    candidate in `ERR_PNPM_NO_IMPORTER_MANIFEST_FOUND` / `Command "dev" not found`.
    (The backend stack is still scaffolded on demand, since its language depends
    on the candidate's request.)"""
    workspace_ops.clear_workspace()
    _SESSIONS.pop(req.session, None)
    _AI_WRITES.pop(req.session, None)
    meta = {
        "candidate_name": req.name or "Candidate",
        "scaffolded_kinds": set(),
        "primary_scaffold_kind": None,
    }
    _SESSION_META[req.session] = meta
    try:
        sc = await workspace_ops.ensure_scaffold("frontend")
        meta["scaffolded_kinds"].add("frontend")
        meta["primary_scaffold_kind"] = "frontend"
        logger.info("pre-scaffolded frontend for %s: %s", req.session, sc.get("scaffolded"))
    except Exception:
        # Never let a scaffold hiccup fail the whole interview start; the
        # reactive path will retry when the AI first writes a frontend file.
        logger.exception("pre-scaffold frontend failed for %s", req.session)
    logger.info("INTERVIEW START — candidate=%r session=%s",
                req.name or "Candidate", req.session)
    return {"ok": True}


@app.post("/reset")
def reset():
    """Wipe the workspace and all in-memory conversations — a fresh assignment."""
    global _SETUP_STARTED, _READY_SINCE
    workspace_ops.clear_workspace()
    _SESSIONS.clear()
    _SESSION_META.clear()
    _AI_WRITES.clear()
    _SETUP_STARTED = None   # re-measure setup time for the next interview
    _READY_SINCE = None
    logger.info("RESET — workspace + sessions cleared")
    return {"status": "reset"}


class ScoreRequest(BaseModel):
    session: str


@app.post("/score")
async def score(req: ScoreRequest):
    """END of interview: score the candidate, bundle the conversation + generated
    code, persist and return the results JSON for the results screen."""
    logger.info("INTERVIEW END — scoring session=%s", req.session)
    with OBSERVABILITY.trace_span("scoring", session=req.session):
        scored = await scoring_system.score_session(
            req.session, ai_writes=_AI_WRITES.get(req.session, {})
        )
    logger.info("SCORE = %s/10 (%s) — session=%s",
                scored["score"]["out_of_10"],
                scored["metrics"], req.session)

    # Reconstruct the conversation (chat format) from the logged turns.
    conversation = []
    for t in prompt_log.read_log(req.session):
        if t.get("prompt") is not None:
            conversation.append({"role": "user", "text": t["prompt"]})
            conversation.append({
                "role": "assistant",
                "text": t.get("reply") or "",
                "files": [f.get("path") for f in (t.get("files") or []) if f.get("path")],
                "runs": t.get("runs") or [],
            })

    # Snapshot the generated code, keyed by workspace path.
    code = {}
    for path in workspace_ops.list_files():
        r = workspace_ops.read_file(path, max_bytes=50000)
        if r.get("ok"):
            code[path] = r["content"]

    result = {
        "candidate_name": _SESSION_META.get(req.session, {}).get("candidate_name", "Candidate"),
        "score": scored["score"],
        "metrics": scored["metrics"],
        "manual_edits": scored.get("manual_edits", []),
        "conversation": conversation,
        "code": code,
    }
    scoring_system.save_result(req.session, result)
    return result


@app.get("/score/{session}")
def get_score(session: str):
    """Fetch a previously computed result (if any)."""
    r = scoring_system.load_result(session)
    return r or {"error": "no result"}


def _history(session: str) -> list[dict]:
    if session not in _SESSIONS:
        _SESSIONS[session] = [{"role": "system", "content": llm.SYSTEM_PROMPT}]
    return _SESSIONS[session]


async def _run_turn(session: str, message: str):
    """Run one chat turn as an async generator of events. Yields dicts:
      {"type":"file","path":...}         a file was written (or skipped)
      {"type":"run","command":...,...}   a command ran
      {"type":"reply","text":...}        the assistant's chat text
      {"type":"done", ...}               final summary (tokens, cost, trace_id)
    Both /chat (collects) and /chat/stream (SSE) consume this — one code path.
    """
    history = _history(session)
    history.append({"role": "user", "content": message})

    files_written: list[dict] = []
    runs: list[dict] = []
    reply_text = ""
    tokens = {"input_tokens": 0, "output_tokens": 0}
    latency_total = 0.0
    trace_id = ""

    with OBSERVABILITY.trace_turn(session, message) as trace_id:
        OBSERVABILITY.record_step("prompt", message)

        # Give JIA CONTEXT of the existing code so it can EDIT properly instead
        # of blindly regenerating whole files (which truncated & broke). If the
        # workspace already has source files, inject a compact snapshot as a
        # system message before this turn's reasoning.
        existing = workspace_ops.snapshot_source()
        if existing and existing != "(workspace is empty)":
            history.append({
                "role": "system",
                "content": (
                    "CURRENT PROJECT FILES (edit these — send the COMPLETE "
                    "updated file via write_file for any you change; do not "
                    "recreate config files):\n\n" + existing
                ),
            })

        nudged = False
        # Which stacks have already been scaffolded THIS SESSION (persists across
        # turns). A full-stack app scaffolds vite-react on one turn and flask on
        # another — each additive, neither wiping the other. Using session state
        # (not a per-turn local) is what stops the old "every turn re-scaffolds
        # and deletes the other stack's files" bug.
        meta = _SESSION_META.setdefault(session, {})
        done_kinds: set[str] = meta.setdefault("scaffolded_kinds", set())
        scaffold_kind = meta.get("primary_scaffold_kind")
        for _round in range(MAX_TOOL_ROUNDS):
            try:
                with OBSERVABILITY.trace_span("llm_call", round=_round):
                    completion = await llm.chat(history)
            except Exception as e:
                # An LLM round can fail (rate limit, provider error, no choices).
                # Don't 500 the whole request — return what we have + a message.
                OBSERVABILITY.log.exception("LLM call failed on round %s", _round)
                if not reply_text:
                    reply_text = (
                        "Sorry, the model had a problem responding "
                        f"({e}). Please try again."
                    )
                break
            assistant_msg = completion["message"]
            latency_total += completion.get("latency_s", 0.0)
            # Record token usage -> real $ cost (remaps OpenRouter's OpenAI-style
            # usage; see observability.record_llm_usage).
            used = OBSERVABILITY.record_llm_usage(
                completion.get("usage"), model=completion.get("model", ""),
                step=f"round{_round}",
            )
            tokens["input_tokens"] += used["input_tokens"]
            tokens["output_tokens"] += used["output_tokens"]

            if assistant_msg.get("content"):
                reply_text = _clean(assistant_msg["content"])
                if reply_text:
                    yield {"type": "reply", "text": reply_text}

            calls = llm.parse_tool_calls(assistant_msg)

            # Append a CLEAN assistant message to history. If the model emitted
            # malformed/concatenated tool_calls, we replace them with the
            # normalized `calls` so the next round sends valid JSON to OpenRouter
            # (a corrupted assistant message otherwise poisons the whole session
            # with "Expected a valid JSON object in the request").
            clean_msg = {"role": "assistant", "content": assistant_msg.get("content") or ""}
            if calls:
                clean_msg["tool_calls"] = [
                    {
                        "id": c["id"],
                        "type": "function",
                        "function": {
                            "name": c["name"],
                            "arguments": json.dumps(c["args"]),
                        },
                    }
                    for c in calls
                ]
            history.append(clean_msg)

            if not calls:
                # Truncation case: the model DID emit tool_calls but they were
                # unparseable (cut off mid-JSON when it hit the token ceiling).
                # Retry once telling it to send smaller, complete files.
                had_raw_calls = bool(assistant_msg.get("tool_calls"))
                if had_raw_calls and not nudged:
                    nudged = True
                    OBSERVABILITY.record_step("truncation-retry", "tool args unparseable; asking to resend")
                    history.append({
                        "role": "user",
                        "content": "Your last file was cut off and couldn't be saved. "
                                   "Please re-send it as ONE write_file call with the "
                                   "COMPLETE file content. If a file is large, keep it "
                                   "concise but complete — no truncation.",
                    })
                    continue

                wants_files = any(
                    kw in reply_text.lower()
                    for kw in ("create", "i will", "i'll", "let's build", "here's", "generate")
                )
                if wants_files and not nudged and not files_written:
                    nudged = True
                    OBSERVABILITY.record_step("nudge", "model announced without emitting files")
                    history.append({
                        "role": "user",
                        "content": "Go ahead and emit the write_file tool calls now "
                                   "for all files — in this response.",
                    })
                    continue
                # Nothing usable and no reply → give the user a real message.
                if not reply_text:
                    reply_text = ("I couldn't complete that edit (the response was "
                                  "cut off). Please try again, or ask for a smaller change.")
                break  # no tools -> the turn is done

            # Auto-scaffold: detect which subfolder stack(s) the files JIA is
            # about to write belong to, and lay down the minimal plumbing FIRST
            # (frontend/ for React, backend/ for Flask or Express) so the app
            # runs. Layout is fixed: frontend/ (React, 5173) + backend/ (Flask or
            # Express, 50000). Each stack is scaffolded AT MOST ONCE per session
            # (tracked in done_kinds), additively — one never wipes the other.
            paths = [
                (c["args"].get("path") or "").lower()
                for c in calls if c["name"] == "write_file"
            ]
            wants_frontend = (
                any(p.endswith((".jsx", ".tsx")) for p in paths)
                or any("vite" in p for p in paths)
                or any(p.startswith("frontend/") for p in paths)
            )
            # Backend language: Flask if any Python signal, else Express (JS).
            wants_flask = any(
                p == "app.py" or p.endswith("/app.py")
                or "requirements.txt" in p or p.endswith(".py")
                for p in paths
            )
            wants_express = (not wants_flask) and any(
                p == "server.js" or p.endswith("/server.js")
                or p.startswith("backend/")
                for p in paths
            )
            plan = [("frontend", wants_frontend),
                    ("backend-flask", wants_flask),
                    ("backend-express", wants_express)]
            for kind, wanted in plan:
                if wanted and kind not in done_kinds:
                    yield {"type": "status", "text": f"Setting up {kind}…"}
                    sc = await workspace_ops.ensure_scaffold(kind)
                    OBSERVABILITY.record_step("scaffold", f"{kind}: {sc.get('scaffolded')}")
                    done_kinds.add(kind)
                    if scaffold_kind is None:
                        scaffold_kind = kind
                        meta["primary_scaffold_kind"] = kind

            # Execute each tool call, recording it for observability.
            for call in calls:
                name, args = call["name"], call["args"]
                t0 = time.perf_counter()
                ok = True
                if name == "write_file":
                    # Safety net: protect the scaffolded frontend build/config
                    # files (package.json, vite.config.js, main.jsx, index.html)
                    # ONLY WHILE THEY ARE VALID. If the scaffold is missing or the
                    # file is broken (e.g. package.json with no `dev` script), we
                    # ALLOW the write so it can be repaired — otherwise the guard
                    # traps the candidate in ERR_PNPM_NO_IMPORTER_MANIFEST_FOUND /
                    # `Command "dev" not found` with no way out.
                    _p = (args.get("path") or "").lower().lstrip("./")
                    _pf = _p[len("frontend/"):] if _p.startswith("frontend/") else _p
                    _is_plumbing = _pf in _PROTECTED_REACT_FILES
                    if _is_plumbing and workspace_ops.plumbing_is_valid(args.get("path") or ""):
                        result = {"path": args.get("path"), "ok": True,
                                  "skipped": "protected template file"}
                        files_written.append(result)
                        OBSERVABILITY.record_step("protect", f"skipped {args.get('path')}")
                        history.append({"role": "tool", "tool_call_id": call["id"],
                                        "content": str(result)})
                        continue
                    try:
                        result = workspace_ops.write_file(args["path"], args["content"])
                        # Remember exactly what the AI wrote, so we can later
                        # detect the candidate's own manual edits to this file.
                        _AI_WRITES.setdefault(session, {})[args["path"]] = args["content"]
                    except Exception as e:
                        result = {"path": args.get("path"), "ok": False, "error": str(e)}
                        ok = False
                    files_written.append(result)
                    yield {"type": "file", "path": result.get("path"), "ok": ok}
                elif name == "read_file":
                    result = workspace_ops.read_file(args.get("path", ""))
                    ok = result.get("ok", False)
                elif name == "run_command":
                    yield {"type": "status", "text": f"$ {args.get('command','')[:60]}"}
                    result = await workspace_ops.run_command(args["command"])
                    ok = result.get("exit_code", 1) == 0
                    runs.append(result)
                    yield {"type": "run", "command": args.get("command"),
                           "exit_code": result.get("exit_code")}
                else:
                    result = {"error": f"unknown tool {name}"}
                    ok = False

                OBSERVABILITY.record_tool_call(
                    name, args=args, result=result, success=ok,
                    latency=round(time.perf_counter() - t0, 3),
                )
                history.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": str(result),
                })

    cost_usd = OBSERVABILITY.total_cost_usd()

    prompt_log.log_turn(session, {
        "trace_id": trace_id,
        "model": llm.OPENROUTER_MODEL,
        "prompt": message,
        "reply": reply_text,
        "files": files_written,
        "runs": runs,
        "input_tokens": tokens["input_tokens"],
        "output_tokens": tokens["output_tokens"],
        "latency_s": round(latency_total, 3),
        "cost_usd": cost_usd,
    })

    yield {
        "type": "done",
        "reply": reply_text,
        "files": files_written,
        "runs": runs,
        "trace_id": trace_id,
        "tokens": tokens,
        "cost_usd": cost_usd,
    }


@app.post("/chat")
async def chat(req: ChatRequest):
    """Non-streaming: drain the turn generator and return the final summary."""
    final = {}
    async for ev in _run_turn(req.session, req.message):
        if ev.get("type") == "done":
            final = ev
    return {
        "reply": final.get("reply", ""),
        "files": final.get("files", []),
        "runs": final.get("runs", []),
        "trace_id": final.get("trace_id", ""),
        "tokens": final.get("tokens", {}),
        "cost_usd": final.get("cost_usd", 0.0),
    }


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """Streaming: emit each turn event as Server-Sent Events so the UI shows
    files/status live as they happen."""
    async def gen():
        try:
            async for ev in _run_turn(req.session, req.message):
                yield f"data: {json.dumps(ev)}\n\n"
        except Exception as e:
            OBSERVABILITY.log.exception("stream turn failed")
            yield f"data: {json.dumps({'type':'done','reply':f'Error: {e}','files':[],'runs':[]})}\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache",
                                      "X-Accel-Buffering": "no"})


class RunRequest(BaseModel):
    session: str
    command: str


@app.post("/run")
async def run(req: RunRequest):
    """Explicit run endpoint (e.g. a Run button in the UI)."""
    result = await workspace_ops.run_command(req.command)
    prompt_log.log_turn(req.session, {"manual_run": req.command, "result": result})
    return result
