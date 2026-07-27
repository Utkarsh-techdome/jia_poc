"""
Observability for the coding-assignment backend, built on AgentArgus.

This module owns all observability setup so the rest of the code stays clean:
  * structured, trace-correlated logging (configure_logging / get_logger)
  * a process-wide Tracer (console by default; OTLP/Jaeger via env, later)
  * a CostTracker that turns OpenRouter token usage into real $ cost
  * a `trace_turn(...)` context manager wrapping one /chat turn in a span

Why a wrapper: AgentArgus is v0.1.0 (alpha) and has two sharp edges we neutralize
here so callers never hit them:
  1. CostTracker.add_usage silently records $0 for OpenAI-style usage dicts
     ({prompt_tokens, completion_tokens}). OpenRouter returns exactly that, so
     record_llm_usage() remaps to Usage(input_tokens, output_tokens).
  2. Agent.run() is synchronous; our handler is async — so we use the low-level
     primitives (Tracer/CostTracker/record_*) directly, never Agent().
If any primitive misbehaves, this module is the single blast-radius to patch.
"""
from __future__ import annotations

import os
import logging
from contextlib import contextmanager

from agentargus import (
    Tracer,
    CostTracker,
    Usage,
    configure_logging,
    get_logger,
    record_tool_call,
    record_step,
)

# ── Logging ────────────────────────────────────────────────────────────────
# color off in json mode; honor LOG_JSON / LOG_LEVEL from env.
_LOG_JSON = os.getenv("LOG_JSON", "false").lower() == "true"
configure_logging(
    level=os.getenv("LOG_LEVEL", "INFO"),
    color=not _LOG_JSON,
    json_format=_LOG_JSON,
)
log = get_logger("coding.obs")

# ── Tracer ─────────────────────────────────────────────────────────────────
# "console" prints a span tree per turn; "memory" keeps them in-process only;
# "otlp" ships to a collector (Jaeger) — flip TRACE_EXPORTER later, no code change.
TRACE_EXPORTER = os.getenv("TRACE_EXPORTER", "console")
try:
    tracer = Tracer(exporter=TRACE_EXPORTER, service_name="coding-assignment")
except Exception:  # bad exporter value / missing otlp deps -> degrade to memory
    log.exception("Tracer init failed for exporter=%s; falling back to memory", TRACE_EXPORTER)
    tracer = Tracer(exporter="memory", service_name="coding-assignment")

# ── Cost tracking ──────────────────────────────────────────────────────────
# Pricing is per 1M tokens (input, output). Supply real numbers via env; the
# default is a safe placeholder so cost is non-zero and visibly wired.
_MODEL = os.getenv("OPENROUTER_MODEL", "google/gemma-4-26b-a4b-it")
_PRICE_IN = float(os.getenv("OPENROUTER_PRICE_IN", "0.06"))    # $/1M input tokens
_PRICE_OUT = float(os.getenv("OPENROUTER_PRICE_OUT", "0.33"))  # $/1M output tokens
cost_tracker = CostTracker(pricing={_MODEL: (_PRICE_IN, _PRICE_OUT)})


def record_llm_usage(usage: dict | None, *, model: str, step: str = "llm_call") -> dict:
    """Record token usage from an OpenRouter response into the CostTracker.

    Neutralizes AgentArgus landmine #1: OpenRouter returns OpenAI-style keys
    (prompt_tokens / completion_tokens), which add_usage would silently score as
    $0. We remap to Usage(input_tokens, output_tokens) explicitly.

    Returns a small dict {input_tokens, output_tokens} for logging/JSONL.
    """
    if not usage:
        return {"input_tokens": 0, "output_tokens": 0}
    in_tok = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    out_tok = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    # Register the model's pricing on the fly if it's not the default one.
    if model not in (cost_tracker.pricing if hasattr(cost_tracker, "pricing") else {}):
        try:
            cost_tracker.register_model(model, (_PRICE_IN, _PRICE_OUT))
        except Exception:
            pass
    try:
        cost_tracker.add_usage(Usage(in_tok, out_tok), model=model, step=step)
    except Exception:
        log.exception("cost add_usage failed")
    return {"input_tokens": in_tok, "output_tokens": out_tok}


def total_cost_usd() -> float:
    """Current cumulative cost across all recorded usage."""
    try:
        b = cost_tracker.total()
        return round(b.input_cost + b.output_cost, 6)
    except Exception:
        return 0.0


@contextmanager
def trace_turn(session: str, prompt: str):
    """Wrap one /chat turn in a span. Yields the current trace_id so the caller
    can stamp it onto the JSONL log for correlation."""
    with tracer.span("chat_turn", session=session, prompt_len=len(prompt or "")):
        trace_id = tracer.current_trace_id() or ""
        log.info("turn start session=%s trace=%s", session, trace_id)
        try:
            yield trace_id
        finally:
            log.info("turn end session=%s trace=%s total_cost=$%s",
                     session, trace_id, total_cost_usd())


@contextmanager
def trace_span(name: str, **attrs):
    """Generic child span (e.g. the LLM call)."""
    with tracer.span(name, **attrs):
        yield


# Re-export the record_* helpers so callers import everything from one place.
__all__ = [
    "log", "tracer", "cost_tracker",
    "record_llm_usage", "total_cost_usd", "trace_turn", "trace_span",
    "record_tool_call", "record_step",
]
