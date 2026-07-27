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


def clear_workspace() -> None:
    """Empty the JIA workspace so a new session starts fresh — EXCEPT
    Docker-volume-backed dependency dirs (node_modules etc.), which the host
    can't delete and don't need clearing. The folder itself is kept."""
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    for entry in WORKSPACE_DIR.iterdir():
        if entry.name in _SKIP_CLEAR:
            continue
        try:
            if entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink()
        except Exception as e:
            # Best-effort: a locked/volume file must not crash startup.
            logger.warning(f"clear_workspace: skipped {entry.name} ({e})")
    logger.info("workspace cleared")


def _safe_path(rel_path: str) -> Path:
    """Resolve a workspace-relative path, refusing anything that escapes root."""
    target = (WORKSPACE_DIR / rel_path).resolve()
    if not str(target).startswith(str(WORKSPACE_DIR)):
        raise ValueError(f"Path escapes workspace: {rel_path!r}")
    return target


def write_file(rel_path: str, content: str) -> dict:
    """Write a file into the workspace. Returns a result summary."""
    target = _safe_path(rel_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    logger.info(f"wrote {rel_path} ({len(content)} bytes)")
    return {"path": rel_path, "bytes": len(content), "ok": True}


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
    """Scaffold a ready-to-run template (node_modules included) into the
    workspace IF it isn't already set up, so React/Python apps run with no
    install. Idempotent: skips if the marker files already exist.
    kind: 'vite-react' | 'flask'."""
    # "Ready" means the REAL manifest is present (not just node_modules, which
    # can be stale from a different scaffold). For vite-react we need BOTH
    # package.json AND populated node_modules — otherwise scaffold fresh.
    if kind == "vite-react":
        check = ("test -f package.json && test -f vite.config.js "
                 "&& test -d node_modules && [ \"$(ls node_modules | wc -l)\" -gt 0 ]")
    else:
        marker = {"flask": "requirements.txt"}.get(kind, "")
        check = f"test -f {marker}" if marker else "false"
    probe = await run_command(check, timeout_s=15)
    if probe.get("exit_code") == 0:
        return {"scaffolded": False, "reason": "already present"}

    # Not ready → wipe any stale/mixed leftovers INSIDE the container first
    # (a prior scaffold of a different kind may have left files + node_modules),
    # then lay down the clean template.
    await run_command(
        "find . -mindepth 1 -maxdepth 1 ! -name node_modules ! -name .pnpm-store "
        "-exec rm -rf {} + ; find node_modules -mindepth 1 -delete 2>/dev/null; true",
        timeout_s=30,
    )
    result = await run_command(f"jia-new {kind}", timeout_s=60)
    ok = result.get("exit_code") == 0
    logger.info(f"ensure_scaffold({kind}) -> ok={ok} stderr={result.get('stderr','')[:120]}")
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
