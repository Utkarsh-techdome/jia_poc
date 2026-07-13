"""
Persistent Wav2Lip inference worker.

Loads model + face ONCE on startup, then processes N sentences without reloading.

Protocol (stdin/stdout, one JSON object per line):
  IN:  {"audio": "/abs/path/audio.wav", "output": "/abs/path/out.mp4"}
  OUT: {"ok": true} | {"ok": false, "error": "..."}

First stdout line after startup: {"ready": true}

Env vars (all optional):
  WAV2LIP_SRC         path to cloned Wav2Lip repo  (default: ./wav2lip)
  WAV2LIP_CHECKPOINT  path to wav2lip_gan.pth       (default: <src>/checkpoints/wav2lip_gan.pth)
  AVATAR_FACE         path to face image/video       (default: ./avatar_face.jpg)
  WAV2LIP_FPS         output frame rate              (default: 25)
"""
import sys, os, json, subprocess

# ── Locate Wav2Lip source ─────────────────────────────────────────────────────
BACKEND_DIR  = os.path.dirname(os.path.abspath(__file__))
WAV2LIP_SRC  = os.environ.get("WAV2LIP_SRC",
                   os.path.join(BACKEND_DIR, "wav2lip"))
sys.path.insert(0, WAV2LIP_SRC)

import numpy as np
import cv2
import torch
import audio as w2l_audio       # wav2lip/audio.py
from models import Wav2Lip      # wav2lip/models/
import face_detection            # wav2lip/face_detection/

# ── Config ────────────────────────────────────────────────────────────────────
CHECKPOINT = os.environ.get(
    "WAV2LIP_CHECKPOINT",
    os.path.join(WAV2LIP_SRC, "checkpoints", "wav2lip_gan.pth"),
)
FACE_PATH = os.environ.get(
    "AVATAR_FACE",
    os.path.join(BACKEND_DIR, "avatar_face.jpg"),
)
FPS        = float(os.environ.get("WAV2LIP_FPS", "25"))
IMG_SIZE   = 96
MEL_STEP   = 16
BATCH_SIZE = 128
PADS       = (0, 10, 0, 0)   # top, bottom, left, right padding for chin
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"


def _log(msg):
    print(f"[wav2lip_worker] {msg}", file=sys.stderr, flush=True)


# ── 1. Load model ─────────────────────────────────────────────────────────────
_log(f"Loading checkpoint from {CHECKPOINT} on {DEVICE} ...")
try:
    # Some distributed checkpoints (e.g. "*-SD-GAN.pt") are TorchScript
    # archives — an already-traced module, not a plain state_dict.
    _model = torch.jit.load(CHECKPOINT, map_location=DEVICE)
    _log("Loaded checkpoint as a TorchScript module.")
except RuntimeError:
    _ckpt = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=False)
    _sd   = {k.replace("module.", ""): v for k, v in _ckpt["state_dict"].items()}
    _model = Wav2Lip()
    _model.load_state_dict(_sd)
_model = _model.to(DEVICE).eval()
_log("Model loaded.")

def _downscale(img, max_dim=1280):
    """Multi-megapixel source photos crash the SFD face detector's conv
    layers with a CUDA OOM — shrink to a sane size first."""
    h, w = img.shape[:2]
    if max(h, w) <= max_dim:
        return img
    scale = max_dim / max(h, w)
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


# ── 2. Load reference face ────────────────────────────────────────────────────
_ext = FACE_PATH.rsplit(".", 1)[-1].lower()
_is_static = _ext in ("jpg", "jpeg", "png")

if _is_static:
    _raw = cv2.imread(FACE_PATH)
    if _raw is None:
        _log(f"ERROR: cannot read face image: {FACE_PATH}")
        sys.exit(1)
    _raw = _downscale(_raw)
    _face_frames = [_raw]
else:
    _cap = cv2.VideoCapture(FACE_PATH)
    _face_frames = []
    while True:
        ret, f = _cap.read()
        if not ret:
            break
        _face_frames.append(_downscale(f))
    _cap.release()
    if not _face_frames:
        _log(f"ERROR: no frames in face video: {FACE_PATH}")
        sys.exit(1)

_log(f"Reference face: {FACE_PATH} ({len(_face_frames)} frame(s), static={_is_static})")

# ── 3. Pre-detect face (once) ─────────────────────────────────────────────────
_log("Running face detection on reference ...")
_detector = face_detection.FaceAlignment(
    face_detection.LandmarksType._2D, flip_input=False, device=DEVICE
)
pady1, pady2, padx1, padx2 = PADS
_preds = _detector.get_detections_for_batch(np.array(_face_frames))
_det_cache = []   # list of (face_crop_bgr, (y1, y2, x1, x2))
for rect, img in zip(_preds, _face_frames):
    if rect is None:
        _log("ERROR: no face detected in reference! Check avatar_face.jpg")
        sys.exit(1)
    y1 = max(0, rect[1] - pady1)
    y2 = min(img.shape[0], rect[3] + pady2)
    x1 = max(0, rect[0] - padx1)
    x2 = min(img.shape[1], rect[2] + padx2)
    _det_cache.append((img[y1:y2, x1:x2].copy(), (y1, y2, x1, x2)))
del _detector
_log("Face detection done — worker ready.")


# ── 4. Per-sentence inference ─────────────────────────────────────────────────
def _infer(audio_path: str, output_path: str) -> None:
    # Load + resample audio to 16 kHz
    wav = w2l_audio.load_wav(audio_path, 16000)
    mel = w2l_audio.melspectrogram(wav)

    # Wav2Lip can't handle NaN from silent/clipped audio
    if np.isnan(mel).any():
        wav = wav + 1e-5 * np.random.randn(*wav.shape).astype(np.float32)
        mel = w2l_audio.melspectrogram(wav)

    # Slice mel into 16-frame chunks aligned to FPS
    mel_chunks = []
    mul = 80.0 / FPS
    i = 0
    while True:
        s = int(i * mul)
        if s + MEL_STEP > mel.shape[1]:
            mel_chunks.append(mel[:, mel.shape[1] - MEL_STEP :])
            break
        mel_chunks.append(mel[:, s : s + MEL_STEP])
        i += 1

    n = len(mel_chunks)
    h, w = _face_frames[0].shape[:2]

    # Write frames to a temporary video-only MP4
    tmp_noaudio = output_path[:-4] + "_noaudio.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(tmp_noaudio, fourcc, FPS, (w, h))

    img_batch, mel_batch, frame_batch, coords_batch = [], [], [], []

    def _flush_batch():
        ib = np.asarray(img_batch, dtype=np.float32)   # [B, 96, 96, 3]
        mb = np.asarray(mel_batch, dtype=np.float32)   # [B, 80, 16]

        # Lower-half mask: zero out bottom half of the face (the "source" image
        # so the model sees only reference lip area)
        mask = ib.copy()
        mask[:, IMG_SIZE // 2 :] = 0
        ib = np.concatenate([mask, ib], axis=3) / 255.0   # [B, 96, 96, 6]

        # Mel: [B, 80, 16] -> [B, 80, 16, 1] -> torch [B, 1, 80, 16]
        mb = mb.reshape(len(mb), mb.shape[1], mb.shape[2], 1)

        img_t = torch.FloatTensor(ib.transpose(0, 3, 1, 2)).to(DEVICE)
        mel_t = torch.FloatTensor(mb.transpose(0, 3, 1, 2)).to(DEVICE)

        with torch.no_grad():
            pred = _model(mel_t, img_t)   # mel first, img second

        pred = (pred.cpu().numpy().transpose(0, 2, 3, 1) * 255).astype(np.uint8)

        for p, orig_frame, (y1, y2, x1, x2) in zip(pred, frame_batch, coords_batch):
            out_frame = orig_frame.copy()
            out_frame[y1:y2, x1:x2] = cv2.resize(p, (x2 - x1, y2 - y1))
            writer.write(out_frame)

    for k in range(n):
        idx = 0 if _is_static else k % len(_face_frames)
        face_crop, coords = _det_cache[idx]
        img_batch.append(cv2.resize(face_crop, (IMG_SIZE, IMG_SIZE)))
        mel_batch.append(mel_chunks[k])
        frame_batch.append(_face_frames[idx].copy())
        coords_batch.append(coords)

        if len(img_batch) >= BATCH_SIZE or k == n - 1:
            _flush_batch()
            img_batch, mel_batch, frame_batch, coords_batch = [], [], [], []

    writer.release()

    # Merge video + audio with ffmpeg. The intermediate file is MPEG-4 Part 2
    # (OpenCV's "mp4v" fourcc), which browsers can't decode in a <video> tag —
    # transcode to H.264 here rather than just muxing/copying the stream.
    r = subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", tmp_noaudio,
            "-i", audio_path,
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-strict", "-2",
            output_path,
        ],
        capture_output=True,
    )
    try:
        os.remove(tmp_noaudio)
    except OSError:
        pass

    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {r.stderr.decode()[-600:]}")


# ── 5. Main loop ──────────────────────────────────────────────────────────────
# Signal readiness to the bridge
print(json.dumps({"ready": True}), flush=True)

for raw_line in sys.stdin:
    raw_line = raw_line.strip()
    if not raw_line:
        continue
    try:
        req = json.loads(raw_line)
        _infer(req["audio"], req["output"])
        print(json.dumps({"ok": True}), flush=True)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), flush=True)
