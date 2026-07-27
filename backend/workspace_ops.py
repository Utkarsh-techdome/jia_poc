"""
Workspace operations: write generated files into the code-server workspace
volume, and run commands inside the IDE container.

Files are written directly to the mounted host directory (WORKSPACE_DIR) that
code-server serves — the editor detects new/changed files automatically, so
they appear in the candidate's IDE without any extension.

Security: every path is resolved and confirmed to stay INSIDE the workspace
root, so a prompt can never coax the model into writing to '../../etc/...'.
"""
from __future__ import annotations

import asyncio
import os
import shutil
from pathlib import Path

import observability as OBSERVABILITY

logger = OBSERVABILITY.get_logger("coding.workspace")

WORKSPACE_DIR = Path(os.getenv("WORKSPACE_DIR", "../ide/JIA")).resolve()
IDE_CONTAINER = os.getenv("IDE_CONTAINER", "coding-ide")
# Where the workspace is mounted INSIDE the container (see ide/docker-compose.yml).
CONTAINER_WORKSPACE = "/home/coder/JIA"


# Dirs that live on Docker-managed volumes (not real host files) — the host
# cannot traverse/delete their pnpm hard-links (WinError 1920), and they don't
# need clearing anyway (dependency caches, harmless to keep). Skip them.
_SKIP_CLEAR = {"node_modules", ".pnpm-store", ".venv", "__pycache__"}

# The frontend/ and backend/ folders are Docker VOLUME MOUNT POINTS (their
# node_modules are mounted volumes). Deleting these folders BREAKS the mount, so
# we clear their CONTENTS in place instead of removing the folders themselves.
_STACK_DIRS = {"frontend", "backend"}


def _clear_dir_contents(d: Path) -> None:
    """Delete everything inside d except volume-backed dep dirs; keep d itself."""
    for entry in d.iterdir():
        if entry.name in _SKIP_CLEAR:
            continue
        try:
            if entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink()
        except Exception as e:
            logger.warning(f"clear_workspace: skipped {entry} ({e})")


def clear_workspace() -> None:
    """Empty the JIA workspace so a new session starts fresh — but PRESERVE the
    frontend/ and backend/ mount-point folders (and all node_modules), which are
    Docker volumes the host must not delete. Their source files are cleared
    in place; everything else at the root is removed."""
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    for entry in WORKSPACE_DIR.iterdir():
        if entry.name in _SKIP_CLEAR:
            continue
        try:
            if entry.name in _STACK_DIRS and entry.is_dir():
                _clear_dir_contents(entry)   # keep the mount point, clear inside
            elif entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink()
        except Exception as e:
            # Best-effort: a locked/volume file must not crash startup.
            logger.warning(f"clear_workspace: skipped {entry.name} ({e})")
    logger.info("workspace cleared")


def _clean_rel_path(rel_path: str) -> str:
    """Sanitize a model-supplied path. The LLM sometimes leaks stray quotes,
    whitespace, or newlines around the path (a mangled tool call), which would
    otherwise create garbage files like `package.json'` or `package.jsons`.
    Strip surrounding quotes/space/newlines and any control tokens."""
    p = (rel_path or "").strip()
    # strip matching surrounding quotes and stray leading/trailing quote chars
    p = p.strip("'\"` \t\r\n")
    # collapse accidental leading "./"
    while p.startswith("./"):
        p = p[2:]
    return p


def _safe_path(rel_path: str) -> Path:
    """Resolve a workspace-relative path, refusing anything that escapes root."""
    clean = _clean_rel_path(rel_path)
    if not clean:
        raise ValueError(f"Empty/invalid path: {rel_path!r}")
    target = (WORKSPACE_DIR / clean).resolve()
    if not str(target).startswith(str(WORKSPACE_DIR)):
        raise ValueError(f"Path escapes workspace: {rel_path!r}")
    return target


def plumbing_is_valid(rel_path: str) -> bool:
    """Is an EXISTING frontend plumbing file valid enough to protect?

    Protection should guard a WORKING scaffold, never trap the candidate when the
    scaffold is missing/broken. So: package.json is 'valid' only if it exists and
    defines a `dev` script; other plumbing (vite.config.js, main.jsx, index.html)
    is 'valid' if it exists and is non-empty. If not valid, the caller should
    ALLOW the write so the file can be repaired."""
    try:
        target = _safe_path(rel_path)
    except Exception:
        return False
    if not target.is_file():
        return False
    try:
        text = target.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return False
    if target.name == "package.json":
        return '"dev"' in text  # must have a runnable dev script
    return bool(text.strip())


def write_file(rel_path: str, content: str) -> dict:
    """Write a file into the workspace. Returns a result summary."""
    clean = _clean_rel_path(rel_path)
    target = _safe_path(rel_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    logger.info(f"wrote {clean} ({len(content)} bytes)")
    return {"path": clean, "bytes": len(content), "ok": True}


# Dirs/files never shown when listing or bundling source (deps, lockfiles, etc.)
_IGNORE_SOURCE = {"node_modules", ".pnpm-store", ".git", "__pycache__",
                  ".venv", "dist", "build"}


def list_files() -> list[str]:
    """Return workspace-relative paths of all SOURCE files (skips node_modules
    etc.). Host-side read of the mounted JIA folder."""
    out: list[str] = []
    if not WORKSPACE_DIR.exists():
        return out
    for p in WORKSPACE_DIR.rglob("*"):
        if any(part in _IGNORE_SOURCE for part in p.relative_to(WORKSPACE_DIR).parts):
            continue
        if p.is_file():
            out.append(p.relative_to(WORKSPACE_DIR).as_posix())
    return sorted(out)


def read_file(rel_path: str, max_bytes: int = 20000) -> dict:
    """Read a source file's content (host-side). Truncates very large files."""
    try:
        target = _safe_path(rel_path)
        if not target.is_file():
            return {"path": rel_path, "ok": False, "error": "not found"}
        text = target.read_text(encoding="utf-8", errors="replace")
        truncated = len(text) > max_bytes
        return {"path": rel_path, "ok": True,
                "content": text[:max_bytes], "truncated": truncated}
    except Exception as e:
        return {"path": rel_path, "ok": False, "error": str(e)}


def snapshot_source(max_files: int = 12, max_bytes_each: int = 6000) -> str:
    """A compact text bundle of the current SOURCE files (path + content) to
    inject into the LLM context so it can edit code with full awareness of
    what's already there. Skips deps and the big template configs."""
    files = [f for f in list_files()
             if f not in ("pnpm-lock.yaml", "package-lock.json")]
    parts: list[str] = []
    for f in files[:max_files]:
        r = read_file(f, max_bytes=max_bytes_each)
        if r.get("ok"):
            body = r["content"]
            if r.get("truncated"):
                body += "\n… (truncated)"
            parts.append(f"--- {f} ---\n{body}")
    return "\n\n".join(parts) if parts else "(workspace is empty)"


async def ensure_scaffold(kind: str) -> dict:
    """Prepare the MINIMUM build plumbing for a stack, ADDITIVELY, so the app is
    runnable — WITHOUT copying a per-project node_modules tree.

    This is a real, blank IDE: we never pre-bake app code or app libraries. The
    AI authors the app and `pnpm add` / `pip install`s whatever it needs. We only
    lay down the un-authorable Vite plumbing and pull base deps from the warm
    global pnpm store (≈1s, hard-linked). See ide/jia-new.

    CRITICAL: NEVER wipes the workspace. The frontend and backend live in
    DISJOINT subfolders (frontend/ and backend/), so preparing one never touches
    the other or the candidate's own edits. Idempotent — no-op when already
    prepared. Kinds:
      frontend        → frontend/ runnable when frontend/package.json +
                        frontend/node_modules exist (jia-new runs pnpm install).
      backend-flask   → backend/requirements.txt exists (AI writes app.py).
      backend-express → backend/package.json exists (AI writes server.js)."""
    if kind == "frontend":
        check = ("test -f frontend/package.json && test -f frontend/vite.config.js "
                 "&& test -d frontend/node_modules "
                 "&& [ \"$(ls frontend/node_modules | wc -l)\" -gt 0 ]")
    elif kind == "backend-flask":
        check = "test -f backend/requirements.txt"
    elif kind == "backend-express":
        check = "test -f backend/package.json"
    else:
        return {"scaffolded": False, "reason": f"unknown kind {kind!r}"}

    probe = await run_command(check, timeout_s=15)
    if probe.get("exit_code") == 0:
        return {"scaffolded": False, "reason": "already present"}

    # Additive — jia-new only creates absent plumbing files and installs base
    # deps from the warm store. Nothing removed; the other stack (if present)
    # stays. React install ≈1s; flask is instant (just ensures requirements.txt).
    result = await run_command(f"jia-new {kind}", timeout_s=120)
    ok = result.get("exit_code") == 0
    logger.info(f"ensure_scaffold({kind}) -> ok={ok} stderr={result.get('stderr','')[:160]}")
    return {"scaffolded": ok, "detail": result}


def _run_sync(args: list[str], timeout_s: int) -> dict:
    """Blocking subprocess run — used via a thread so it works on ANY event
    loop. Windows' default asyncio SelectorEventLoop (what uvicorn --reload
    uses) does NOT support create_subprocess_exec (raises NotImplementedError),
    so we must NOT use asyncio subprocesses here."""
    import subprocess
    try:
        proc = subprocess.run(
            args, capture_output=True, timeout=timeout_s,
        )
        return {
            "exit_code": proc.returncode,
            "stdout": proc.stdout.decode(errors="replace")[-8000:],
            "stderr": proc.stderr.decode(errors="replace")[-4000:],
        }
    except subprocess.TimeoutExpired:
        return {"exit_code": -1, "stdout": "", "stderr": f"timed out after {timeout_s}s"}
    except Exception as e:
        return {"exit_code": -1, "stdout": "", "stderr": str(e)}


async def run_command(command: str, timeout_s: int = 60) -> dict:
    """Run a shell command in the workspace, inside the IDE container via
    `docker exec`. Returns {command, exit_code, stdout, stderr}.

    Runs the blocking subprocess in a thread (asyncio.to_thread) so it works on
    Windows' SelectorEventLoop, which can't spawn asyncio subprocesses.
    `bash -c` (NOT -lc): the code-server image's login shell can mangle -lc.
    """
    args = [
        "docker", "exec", "-w", CONTAINER_WORKSPACE, IDE_CONTAINER,
        "bash", "-c", command,
    ]
    res = await asyncio.to_thread(_run_sync, args, timeout_s)
    res["command"] = command
    logger.info(f"ran {command!r} -> exit {res['exit_code']}")
    return res
