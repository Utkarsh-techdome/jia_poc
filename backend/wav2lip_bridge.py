"""
Async bridge to the persistent Wav2Lip worker subprocess.

Uses asyncio.to_thread + blocking subprocess.Popen so it works on Windows
with any event loop (no ProactorEventLoop required).
"""
import os
import sys
import json
import asyncio
import logging
import tempfile
import subprocess

logger = logging.getLogger(__name__)

_WORKER_SCRIPT = os.path.join(os.path.dirname(__file__), "wav2lip_worker.py")
_WAV2LIP_SRC = os.environ.get("WAV2LIP_SRC", r"D:\Wav2Lip")
_WORKER_PYTHON = os.environ.get(
    "WAV2LIP_PYTHON", os.path.join(_WAV2LIP_SRC, "venv", "Scripts", "python.exe")
)

_proc: subprocess.Popen | None = None
_lock = asyncio.Lock()


def _start_worker() -> subprocess.Popen:
    """Spawn the worker and block until it signals ready. Runs in a thread."""
    logger.info("Starting Wav2Lip worker (model load may take ~60 s) ...")
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.Popen(
        [_WORKER_PYTHON, _WORKER_SCRIPT],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=None,   # worker stderr prints directly to our terminal
        env=env,
    )
    raw = proc.stdout.readline()
    if not raw:
        raise RuntimeError("Wav2Lip worker exited before signalling ready")
    msg = json.loads(raw)
    if not msg.get("ready"):
        raise RuntimeError(f"Unexpected ready message: {msg}")
    logger.info("Wav2Lip worker is ready.")
    return proc


def _blocking_generate(proc: subprocess.Popen, wav_bytes: bytes) -> bytes | None:
    """Send audio to the worker, wait for MP4. Runs in a thread."""
    with tempfile.TemporaryDirectory() as tmpdir:
        audio_path  = os.path.join(tmpdir, "audio.wav")
        output_path = os.path.join(tmpdir, "output.mp4")

        with open(audio_path, "wb") as f:
            f.write(wav_bytes)

        req = json.dumps({"audio": audio_path, "output": output_path}) + "\n"
        proc.stdin.write(req.encode())
        proc.stdin.flush()

        raw = proc.stdout.readline()
        if not raw:
            raise RuntimeError("Worker closed stdout unexpectedly")

        resp = json.loads(raw)
        if not resp.get("ok"):
            logger.error(f"Wav2Lip error: {resp.get('error')}")
            return None

        with open(output_path, "rb") as f:
            return f.read()


async def generate_video(wav_bytes: bytes) -> bytes | None:
    """
    Convert WAV bytes → lip-synced MP4 bytes.
    Returns None on failure. Calls are serialised (one inference at a time).
    """
    global _proc

    async with _lock:
        # Start (or restart) worker if needed
        if _proc is None or _proc.poll() is not None:
            _proc = await asyncio.to_thread(_start_worker)

        return await asyncio.to_thread(_blocking_generate, _proc, wav_bytes)
