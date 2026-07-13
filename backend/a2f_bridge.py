"""
Audio2Face-3D subprocess bridge.

Converts WAV bytes (any sample rate) to 16 kHz mono, writes a temp file,
runs a2f-cli.exe, parses JSON stdout, and returns blendshape frame data.

Return value on success:
  {
    "fps_num":     int,           # 60
    "fps_den":     int,           # 1
    "weight_count": int,          # 53 for Mark/SkinTongue
    "frames":      [[float, ...]] # one inner list per animation frame
  }

Blendshape index → ARKit morph-target name (weight_count 53, identity=Mark):
  0  eyeBlinkLeft        7  eyeBlinkRight      14 jawForward
  1  eyeLookDownLeft*    8  eyeLookDownRight*  15 jawRight*
  2  eyeLookInLeft*      9  eyeLookInRight*    16 jawLeft*
  3  eyeLookOutLeft*     10 eyeLookOutRight*   17 jawOpen
  4  eyeLookUpLeft*      11 eyeLookUpRight*    18 mouthClose
  5  eyeSquintLeft       12 eyeSquintRight     19 mouthFunnel
  6  eyeWideLeft         13 eyeWideRight       20 mouthPucker
  21 mouthRight*  22 mouthLeft*  23-50 remaining ARKit  51 null  52 tongueOut
  (* inactive for this character — always 0)
"""
import io
import json
import logging
import os
import subprocess
import tempfile

import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
A2F_CLI    = r"D:\Audio2Face-3D-SDK\_build\release\audio2face-sdk\bin\a2f-cli.exe"
MODEL_JSON = r"D:\Audio2Face-3D-SDK\_data\audio2face-models\audio2face-3d-v3.0\model.json"
IDENTITY   = 2      # 0=Claire  1=James  2=Mark
TIMEOUT_S  = 120    # generous for TRT warm-up on first call

_DLL_DIRS = [
    r"D:\Audio2Face-3D-SDK\_build\release\audio2x-sdk\bin",
    r"D:\TensorRT-10.16.1.11\bin",
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin",
]

# ── Helpers ────────────────────────────────────────────────────────────────────

def _dll_env() -> dict:
    env = os.environ.copy()
    env["PATH"] = ";".join(_DLL_DIRS) + ";" + env.get("PATH", "")
    return env


def _to_16k_mono_wav(wav_bytes: bytes) -> bytes:
    """Resample and convert WAV to 16 kHz mono float32 WAV using linear interp."""
    data, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        n_out = int(round(len(data) * 16000 / sr))
        xp = np.arange(len(data))
        data = np.interp(np.linspace(0, len(data) - 1, n_out), xp, data).astype(np.float32)
    out = io.BytesIO()
    sf.write(out, data, 16000, subtype="FLOAT", format="WAV")
    return out.getvalue()

# ── Public API ─────────────────────────────────────────────────────────────────

def get_blendshapes(wav_bytes: bytes) -> dict | None:
    """
    Run a2f-cli.exe on wav_bytes (any sample rate).

    Returns the parsed JSON dict or None on any error (missing exe, timeout,
    bad model, etc.).  Callers should treat None as "no blendshapes" and still
    send the audio without face animation data.
    """
    if not os.path.isfile(A2F_CLI):
        logger.warning("a2f-cli not found at %s — skipping blendshapes", A2F_CLI)
        return None

    try:
        wav16 = _to_16k_mono_wav(wav_bytes)
    except Exception as exc:
        logger.error("a2f resample failed: %s", exc)
        return None

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(wav16)
            tmp_path = f.name

        result = subprocess.run(
            [A2F_CLI, tmp_path, MODEL_JSON, str(IDENTITY)],
            capture_output=True,
            text=True,
            env=_dll_env(),
            timeout=TIMEOUT_S,
        )

        if result.returncode != 0:
            logger.error("a2f-cli rc=%d stderr=%s", result.returncode, result.stderr[:400])
            return None

        data = json.loads(result.stdout)
        logger.debug(
            "a2f: %d frames  weight_count=%d",
            len(data.get("frames", [])),
            data.get("weight_count", 0),
        )
        return data

    except subprocess.TimeoutExpired:
        logger.error("a2f-cli timed out after %ds", TIMEOUT_S)
        return None
    except json.JSONDecodeError as exc:
        logger.error("a2f-cli JSON parse error: %s  stdout[:200]=%s", exc, result.stdout[:200])
        return None
    except Exception as exc:
        logger.error("get_blendshapes unexpected error: %s", exc)
        return None
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
