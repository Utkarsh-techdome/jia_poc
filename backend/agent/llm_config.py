"""
LLM provider for the LiveKit agent — Gemma 4 26B (MoE, native tool-calling)
served via OpenRouter through LiveKit's OpenAI-compatible plugin.

Gemma 4 26B A4B is a MoE model (3.8B active/token) with native function
calling, which is what powers the interview tools (repeat_question,
easy_explain, ask_followup, next_question).

Prompt caching: OpenRouter honours Anthropic-style cache_control on message
segments for models that support it, but caching for open models like Gemma is
handled provider-side automatically when the prompt PREFIX is stable. We keep
the persona/system prompt byte-for-byte stable across turns (the per-question
directive is appended by the controller as its own trailing segment) so the
provider can reuse the cached prefix. See controller.py for how the stable
prefix is assembled.
"""
import os
import logging
from livekit.plugins import openai

logger = logging.getLogger(__name__)

OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "google/gemma-4-26b-a4b-it")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def build_llm() -> openai.LLM:
    """Construct the OpenRouter-backed LLM for the AgentSession.

    Uses the explicit base_url form rather than LLM.with_openrouter() so the
    referer/title headers OpenRouter uses for attribution are set, and so a
    missing key fails loudly here.
    """
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set — required for the LLM.")

    logger.info(f"LLM: OpenRouter model={OPENROUTER_MODEL}")
    return openai.LLM(
        model=OPENROUTER_MODEL,
        api_key=api_key,
        base_url=OPENROUTER_BASE_URL,
        temperature=0.6,
    )
