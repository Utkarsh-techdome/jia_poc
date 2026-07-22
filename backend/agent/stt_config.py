"""
STT provider for the LiveKit agent — Sarvam streaming speech-to-text.

The Sarvam plugin ships with livekit-agents[sarvam] and speaks Sarvam's
streaming API, emitting interim + final transcripts. Interim transcripts are
what the Next.js UI renders as the candidate's "live" spoken text.
"""
import os
import logging
from livekit.plugins import sarvam

logger = logging.getLogger(__name__)

SARVAM_STT_MODEL = os.getenv("SARVAM_STT_MODEL", "saarika:v2.5")
SARVAM_STT_LANGUAGE = os.getenv("SARVAM_STT_LANGUAGE", "en-IN")


def build_stt() -> sarvam.STT:
    """Construct the Sarvam streaming STT used by the AgentSession.

    api_key is read from SARVAM_API_KEY by the plugin. We pass it explicitly
    so a missing key fails loudly at startup rather than on the first frame.
    """
    api_key = os.getenv("SARVAM_API_KEY")
    if not api_key:
        raise RuntimeError("SARVAM_API_KEY is not set — required for Sarvam STT.")

    logger.info(f"STT: Sarvam model={SARVAM_STT_MODEL} language={SARVAM_STT_LANGUAGE}")
    # saaras:v3 is Sarvam's current, most-accurate model (benchmarked on
    # Indian-English accents). language en-IN pins English recognition.
    # NOTE: Sarvam transcribe mode has no prompt/vocabulary biasing (prompt is
    # translate-mode only) and emits FINAL transcripts only — no interim/partial
    # results — so the candidate's words appear when they pause, not word-by-word.
    # high_vad_sensitivity tightens end-of-speech so turns feel snappier.
    return sarvam.STT(
        api_key=api_key,
        language=SARVAM_STT_LANGUAGE,
        model=SARVAM_STT_MODEL,
        high_vad_sensitivity=True,
    )
