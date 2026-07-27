"""
Scoring system — evaluates how well the candidate instructed the AI, records the
result, and bundles the conversation + generated code into a report.

Public API:
    score_session(session)       -> {score, metrics}  (LLM-judge + metrics)
    save_result(session, result) -> Path              (persist results JSON)
    load_result(session)         -> dict | None
"""
from .scoring import score_session
from .results_store import save_result, load_result

__all__ = ["score_session", "save_result", "load_result"]
