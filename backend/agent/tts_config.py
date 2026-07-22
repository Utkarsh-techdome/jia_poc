"""
TTS provider for the LiveKit agent.

Default: Kokoro, served via Kokoro-FastAPI (an OpenAI-compatible /v1/audio
endpoint). LiveKit's openai.TTS points straight at it — no custom plugin.

    docker run -p 8880:8880 ghcr.io/remsky/kokoro-fastapi-cpu:latest

Swap: set TTS_PROVIDER=sarvam in .env to use Sarvam TTS instead (one vendor
for STT+TTS, no Docker). Kept behind a single switch so the change is one env
var, per the design decision to keep Kokoro for now but make swapping trivial.
"""
import os
import logging

from livekit.plugins import openai

logger = logging.getLogger(__name__)

TTS_PROVIDER = os.getenv("TTS_PROVIDER", "kokoro").lower()

KOKORO_BASE_URL = os.getenv("KOKORO_BASE_URL", "http://localhost:8880/v1")
KOKORO_VOICE = os.getenv("KOKORO_VOICE", "af_heart")

SARVAM_TTS_MODEL = os.getenv("SARVAM_TTS_MODEL", "bulbul:v2")
SARVAM_TTS_SPEAKER = os.getenv("SARVAM_TTS_SPEAKER", "anushka")


def build_tts():
    """Construct the TTS used by the AgentSession, per TTS_PROVIDER."""
    if TTS_PROVIDER == "sarvam":
        from livekit.plugins import sarvam
        api_key = os.getenv("SARVAM_API_KEY")
        if not api_key:
            raise RuntimeError("SARVAM_API_KEY is not set — required for Sarvam TTS.")
        logger.info(f"TTS: Sarvam model={SARVAM_TTS_MODEL} speaker={SARVAM_TTS_SPEAKER}")
        return sarvam.TTS(
            api_key=api_key,
            target_language_code=os.getenv("SARVAM_STT_LANGUAGE", "en-IN"),
            model=SARVAM_TTS_MODEL,
            speaker=SARVAM_TTS_SPEAKER,
            # Clarity: highest sample rate the API supports, natural pace.
            speech_sample_rate=24000,
            pace=0.95,
        )

    # Kokoro-FastAPI (OpenAI-compatible). api_key is unused by the local
    # server but the client requires a non-empty string.
    logger.info(f"TTS: Kokoro-FastAPI base_url={KOKORO_BASE_URL} voice={KOKORO_VOICE}")
    # response_format="wav": the plugin's default `pcm` stream from
    # Kokoro-FastAPI yields no parseable frames ("no audio frames were pushed"),
    # so the candidate hears silence. wav is decoded reliably.
    return openai.TTS(
        base_url=KOKORO_BASE_URL,
        api_key="not-needed",
        model="kokoro",
        voice=KOKORO_VOICE,
        response_format="wav",
    )
