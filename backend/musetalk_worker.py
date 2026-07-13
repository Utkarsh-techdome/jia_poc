"""
Persistent MuseTalk inference worker.

Loads MuseTalk's models (UNet, VAE, Whisper feature extractor, face parser) and
prepares ONE avatar ONCE on startup, then processes N sentences without
reloading. Protocol matches wav2lip_worker.py exactly, so musetalk_bridge.py
is a drop-in structural twin of wav2lip_bridge.py.

Protocol (stdin/stdout, one JSON object per line):
  IN:  {"audio": "/abs/path/audio.wav", "output": "/abs/path/out.mp4"}
  OUT: {"ok": true} | {"ok": false, "error": "..."}

First stdout line after startup: {"ready": true}

Env vars:
  MUSETALK_SRC     path to cloned MuseTalk repo         (default: D:\\MuseTalk)
  MUSETALK_FFMPEG  path to ffmpeg's bin directory        (default: looked up via PATH)
  AVATAR_FACE      path to face image/video/image-dir    (default: ./avatar_face.jpg)
  MUSETALK_FPS     output frame rate                     (default: 25)

Notes:
  - realtime_inference.py is a script, not a library: its Avatar class and
    inference()/prepare_material() methods read model objects (vae, unet, pe,
    audio_processor, whisper, fp) and an `args` namespace as MODULE GLOBALS,
    set up inside its `if __name__ == "__main__":` block. Since we import it
    instead of running it, we replicate that block here and set those globals
    on the imported module object ourselves — this is the only way to reuse
    their tested inference code without forking/duplicating it.
  - Avatar preparation (face detection, latent/mask extraction) is a slow
    one-time step per avatar. We cache it under MuseTalk's own
    results/v15/avatars/<avatar_id>/ and only re-run it if AVATAR_FACE has
    changed since the last prepared run (so swapping the avatar image is just
    "change AVATAR_FACE, restart the worker").
  - MuseTalk's own code prints logging and tqdm progress bars to stdout,
    which would corrupt our stdout JSON protocol. We redirect the real
    process stdout to _real_stdout immediately and repoint sys.stdout at
    stderr for everything else (mirrors how wav2lip_worker.py's stderr is
    left to print straight to the terminal) — only our own protocol
    messages below go to _real_stdout.
"""
import sys
import os
import json
import shutil
import argparse
import hashlib
import cv2

_real_stdout = sys.stdout
sys.stdout = sys.stderr

MUSETALK_SRC = os.environ.get("MUSETALK_SRC", r"D:\MuseTalk")
FFMPEG_DIR = os.environ.get("MUSETALK_FFMPEG", "")
AVATAR_FACE = os.environ.get(
    "AVATAR_FACE", os.path.join(os.path.dirname(__file__), "avatar_face.jpg")
)
FPS = int(os.environ.get("MUSETALK_FPS", "25"))
AVATAR_ID = "jia_avatar"

sys.path.insert(0, MUSETALK_SRC)
sys.path.insert(0, os.path.join(MUSETALK_SRC, "scripts"))
os.chdir(MUSETALK_SRC)  # Avatar's paths (./results/...) are relative to this

if FFMPEG_DIR and FFMPEG_DIR not in os.environ["PATH"]:
    os.environ["PATH"] = FFMPEG_DIR + os.pathsep + os.environ["PATH"]

import torch
from transformers import WhisperModel
import realtime_inference as ri  # noqa: E402  (module globals set below)


def _log(msg):
    print(f"[musetalk_worker] {msg}", file=sys.stderr, flush=True)


# ── 1. Load models once, mirroring realtime_inference.py's __main__ block ────
_log("Loading MuseTalk models ...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

vae, unet, pe = ri.load_all_model(
    unet_model_path=os.path.join(MUSETALK_SRC, "models", "musetalkV15", "unet.pth"),
    vae_type="sd-vae",
    unet_config=os.path.join(MUSETALK_SRC, "models", "musetalkV15", "musetalk.json"),
    device=device,
)
timesteps = torch.tensor([0], device=device)
pe = pe.half().to(device)
vae.vae = vae.vae.half().to(device)
unet.model = unet.model.half().to(device)

audio_processor = ri.AudioProcessor(
    feature_extractor_path=os.path.join(MUSETALK_SRC, "models", "whisper")
)
weight_dtype = unet.model.dtype
whisper = WhisperModel.from_pretrained(os.path.join(MUSETALK_SRC, "models", "whisper"))
whisper = whisper.to(device=device, dtype=weight_dtype).eval()
whisper.requires_grad_(False)

fp = ri.FaceParsing(left_cheek_width=90, right_cheek_width=90)

# realtime_inference.Avatar/.inference()/.prepare_material() read these as
# module globals, not as method arguments — see module docstring above.
ri.args = argparse.Namespace(
    version="v15",
    extra_margin=10,
    parsing_mode="jaw",
    skip_save_images=False,
    audio_padding_length_left=2,
    audio_padding_length_right=2,
)
ri.device = device
ri.vae = vae
ri.unet = unet
ri.pe = pe
ri.audio_processor = audio_processor
ri.whisper = whisper
ri.weight_dtype = weight_dtype
ri.timesteps = timesteps
ri.fp = fp
_log("Models loaded.")


# ── 2. Prepare (or load cached) avatar ───────────────────────────────────────
def _face_fingerprint(path):
    """Detect AVATAR_FACE changes across restarts so we know to re-prepare."""
    stat = os.stat(path)
    return hashlib.sha1(f"{path}:{stat.st_mtime}:{stat.st_size}".encode()).hexdigest()


def _prepare_avatar_source(path, max_dim=1280):
    """
    Downscale a static image if it's larger than max_dim on its longest side.
    MuseTalk's face detector runs a full-resolution conv pass with no internal
    resizing — a 4912x7360 source photo tried to allocate 77GB in one conv
    layer. Video/directory inputs pass through untouched; only the (small)
    resized copy is handed to MuseTalk, never the original file.
    """
    if os.path.splitext(path)[1].lower() not in (".jpg", ".jpeg", ".png"):
        return path
    img = cv2.imread(path)
    h, w = img.shape[:2]
    if max(h, w) <= max_dim:
        return path
    scale = max_dim / max(h, w)
    resized = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    out_path = os.path.join(MUSETALK_SRC, "results", "_avatar_source_resized.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, resized)
    _log(f"Downscaled avatar source {w}x{h} -> {resized.shape[1]}x{resized.shape[0]}")
    return out_path


_avatar_path = os.path.join(MUSETALK_SRC, "results", "v15", "avatars", AVATAR_ID)
_info_path = os.path.join(_avatar_path, "avator_info.json")
_fingerprint = _face_fingerprint(AVATAR_FACE)  # fingerprint the ORIGINAL, not the resized copy

_needs_preparation = True
if os.path.exists(_info_path):
    with open(_info_path) as f:
        _cached_info = json.load(f)
    if _cached_info.get("face_fingerprint") == _fingerprint:
        _needs_preparation = False
    else:
        _log("AVATAR_FACE changed since last run — re-preparing avatar.")
        shutil.rmtree(_avatar_path)

_avatar_source = _prepare_avatar_source(AVATAR_FACE)
_log(f"{'Preparing new' if _needs_preparation else 'Loading cached'} avatar from {AVATAR_FACE} ...")
avatar = ri.Avatar(
    avatar_id=AVATAR_ID,
    video_path=_avatar_source,
    bbox_shift=0,  # forced to 0 for v15 (see realtime_inference.py __main__)
    batch_size=16,
    preparation=_needs_preparation,
)
if _needs_preparation:
    # Avatar.prepare_material() doesn't know about our fingerprint field —
    # stamp it into avator_info.json ourselves so the next restart can compare.
    with open(_info_path) as f:
        _info = json.load(f)
    _info["face_fingerprint"] = _fingerprint
    with open(_info_path, "w") as f:
        json.dump(_info, f)
_log("Avatar ready.")


# ── 3. Main loop ──────────────────────────────────────────────────────────────
print(json.dumps({"ready": True}), file=_real_stdout, flush=True)

_counter = 0
for raw_line in sys.stdin:
    raw_line = raw_line.strip()
    if not raw_line:
        continue
    try:
        req = json.loads(raw_line)
        _counter += 1
        out_name = f"req_{_counter}"
        avatar.inference(req["audio"], out_name, FPS, False)
        produced = os.path.join(avatar.video_out_path, out_name + ".mp4")
        shutil.move(produced, req["output"])
        print(json.dumps({"ok": True}), file=_real_stdout, flush=True)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=_real_stdout, flush=True)
