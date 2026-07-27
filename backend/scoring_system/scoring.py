"""
Interview scoring — how well did the candidate INSTRUCT the AI to build software?

Combines:
  * hard metrics from the logged transcript (iterations, tokens per turn)
  * an LLM-as-judge pass over the candidate's prompts (specificity, clarity,
    iteration efficiency, whether they drove the AI to a working result)

Produces a score out of 10 and a 3-4 line summary of why. Never raises — on any
failure it falls back to a metric-only score so the results screen always works.
"""
from __future__ import annotations

import difflib
import json
import re

import llm
import prompt_log
import workspace_ops
import observability as OBSERVABILITY

logger = OBSERVABILITY.get_logger("coding.scoring")

_EDIT_SYSTEM = """The candidate MANUALLY edited AI-generated code by hand (a \
positive signal — it shows they understood and improved the code). You are given \
unified diffs of what they changed. For EACH file, explain in ONE sentence what \
they changed and what it does. Return ONLY JSON:
{"edits": [{"file": "<path>", "summary": "<one sentence: what changed + what it does>"}]}"""


async def detect_manual_edits(ai_writes: dict[str, str]) -> list[dict]:
    """Compare the CURRENT workspace files against what the AI last wrote to find
    the candidate's own hand-edits. Returns a list of
    {file, diff, summary} — summary is filled by an LLM pass describing what the
    change does. Never raises."""
    if not ai_writes:
        return []
    edits: list[dict] = []
    for path, ai_content in ai_writes.items():
        cur = workspace_ops.read_file(path, max_bytes=50000)
        if not cur.get("ok"):
            continue  # file deleted or unreadable
        current = cur["content"]
        if current.strip() == (ai_content or "").strip():
            continue  # unchanged by the candidate
        diff = "".join(difflib.unified_diff(
            (ai_content or "").splitlines(keepends=True),
            current.splitlines(keepends=True),
            fromfile=f"{path} (AI)", tofile=f"{path} (candidate)", n=2,
        ))[:4000]
        edits.append({"file": path, "diff": diff, "summary": ""})

    if not edits:
        return []

    # LLM pass: describe what each manual edit does.
    try:
        diffs_text = "\n\n".join(f"### {e['file']}\n{e['diff']}" for e in edits)
        completion = await llm.chat([
            {"role": "system", "content": _EDIT_SYSTEM},
            {"role": "user", "content": "Manual edits (unified diffs):\n\n" + diffs_text},
        ], use_tools=False)
        m = re.search(r"\{.*\}", completion["message"].get("content") or "", re.DOTALL)
        if m:
            described = json.loads(m.group(0)).get("edits", [])
            by_file = {d.get("file"): d.get("summary", "") for d in described}
            for e in edits:
                e["summary"] = by_file.get(e["file"], "Candidate modified this file.")
    except Exception:
        logger.exception("manual-edit description failed")
        for e in edits:
            e["summary"] = e["summary"] or "Candidate modified this file."

    logger.info("detected %d manually-edited file(s)", len(edits))
    return edits

_JUDGE_SYSTEM = """You are evaluating how well a candidate instructed an AI \
coding assistant during a timed assignment. You are NOT judging the AI — you are \
judging the CANDIDATE'S PROMPTS: were they specific (naming files, structure, \
behavior, edge cases), clear, and efficient, or vague and scattershot?

You will be given the candidate's prompts (in order) and some metrics. Return \
ONLY a JSON object, no other text:
{"score": <integer 0-10>, "summary": "<3-4 sentence explanation of the score, \
referencing prompt specificity, clarity, and how effectively they drove the AI>"}

Scoring guide: 8-10 = precise, well-structured prompts that got results fast; \
5-7 = workable but some vagueness or extra iterations; 0-4 = vague, unclear, or \
unable to drive the AI to a result."""


def _extract_metrics(turns: list[dict]) -> dict:
    """Aggregate hard metrics from the logged turns."""
    # Only count real chat turns (they have a 'prompt'); skip manual /run entries.
    chat_turns = [t for t in turns if "prompt" in t]
    total_in = sum(int(t.get("input_tokens") or 0) for t in chat_turns)
    total_out = sum(int(t.get("output_tokens") or 0) for t in chat_turns)
    files = set()
    for t in chat_turns:
        for f in t.get("files") or []:
            if f.get("path"):
                files.add(f["path"])
    cost = 0.0
    for t in chat_turns:
        cost = max(cost, float(t.get("cost_usd") or 0.0))  # cumulative → take max
    return {
        "iterations": len(chat_turns),
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "files": len(files),
        "cost_usd": round(cost, 6),
    }


def _parse_judge(text: str) -> dict | None:
    """Defensively pull {score, summary} from the judge's reply."""
    if not text:
        return None
    # Find the first JSON object in the text.
    m = re.search(r"\{.*\}", text, re.DOTALL)
    raw = m.group(0) if m else text
    try:
        obj = json.loads(raw)
        score = int(obj.get("score"))
        summary = str(obj.get("summary") or "").strip()
        if 0 <= score <= 10 and summary:
            return {"score": score, "summary": summary}
    except Exception:
        pass
    return None


async def score_session(session: str, ai_writes: dict[str, str] | None = None) -> dict:
    """Score a session. Returns {score:{out_of_10,summary}, metrics, manual_edits}.

    ai_writes: {path: last-AI-written-content} for the session — used to detect
    the candidate's own manual edits (a positive signal, reported + rewarded)."""
    turns = prompt_log.read_log(session)
    metrics = _extract_metrics(turns)

    # Detect + describe the candidate's manual code edits (positive signal).
    manual_edits = await detect_manual_edits(ai_writes or {})
    metrics["manual_edits"] = len(manual_edits)

    prompts = [t["prompt"] for t in turns if t.get("prompt")]

    # Metric-only fallback (used if the judge fails).
    def _fallback() -> dict:
        # Simple heuristic: reasonable iteration count + files produced → mid score.
        base = 5
        if metrics["files"] > 0:
            base += 2
        if metrics["iterations"] and metrics["iterations"] <= 4:
            base += 1  # got there efficiently
        base = max(0, min(10, base))
        return {
            "out_of_10": base,
            "summary": (
                "Scored from activity metrics (the detailed evaluation was "
                f"unavailable). The candidate used {metrics['iterations']} "
                f"prompt(s) and produced {metrics['files']} file(s)."
            ),
        }

    if not prompts:
        return {"score": {"out_of_10": 0,
                          "summary": "No prompts were submitted during the interview."},
                "metrics": metrics, "manual_edits": manual_edits}

    # agentargus: record the metrics + each candidate prompt as steps so the
    # judged decision is fully observable in the trace.
    OBSERVABILITY.record_step("score.metrics", str(metrics))
    for i, p in enumerate(prompts):
        OBSERVABILITY.record_step(f"score.prompt{i+1}", p[:300])

    edits_note = ""
    if manual_edits:
        edits_note = (
            "\n\nThe candidate ALSO manually edited the AI-generated code "
            f"({len(manual_edits)} file(s)) — a strong positive signal of code "
            "understanding. Their edits:\n"
            + "\n".join(f"- {e['file']}: {e['summary']}" for e in manual_edits)
            + "\nReward this in the score."
        )

    # Build the judge input.
    numbered = "\n".join(f"{i+1}. {p}" for i, p in enumerate(prompts))
    user_content = (
        f"CANDIDATE PROMPTS (in order):\n{numbered}\n\n"
        f"METRICS: iterations={metrics['iterations']}, "
        f"input_tokens={metrics['total_input_tokens']}, "
        f"output_tokens={metrics['total_output_tokens']}, "
        f"files_generated={metrics['files']}, "
        f"manual_edits={metrics['manual_edits']}."
        f"{edits_note}\n\n"
        "Return the JSON score now."
    )
    try:
        with OBSERVABILITY.trace_span("scoring.judge", prompts=len(prompts)):
            completion = await llm.chat([
                {"role": "system", "content": _JUDGE_SYSTEM},
                {"role": "user", "content": user_content},
            ], use_tools=False)
        # agentargus cost tracking: the judge call's tokens count too.
        OBSERVABILITY.record_llm_usage(
            completion.get("usage"), model=completion.get("model", ""),
            step="scoring_judge",
        )
        judged = _parse_judge(completion["message"].get("content") or "")
    except Exception:
        logger.exception("judge call failed")
        judged = None

    if not judged:
        logger.info("judge unavailable — using metric-only fallback score")
        fb = _fallback()
        if manual_edits:
            fb["out_of_10"] = min(10, fb["out_of_10"] + 1)
            fb["summary"] += f" They also manually edited {len(manual_edits)} file(s)."
        return {"score": fb, "metrics": metrics, "manual_edits": manual_edits}

    logger.info("judge scored %s/10 (%d manual edits)", judged["score"], len(manual_edits))
    return {
        "score": {"out_of_10": judged["score"], "summary": judged["summary"]},
        "metrics": metrics,
        "manual_edits": manual_edits,
    }
