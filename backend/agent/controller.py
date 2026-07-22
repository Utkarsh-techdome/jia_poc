"""
InterviewController — the interview's state machine and single source of truth.

Owns everything that must NOT be left to the LLM's discretion:

  * which question comes next (sequence across the loaded banks)
  * the follow-up budget per question (the anti-loop guarantee)
  * the recorded Q&A transcript (question -> answer, with follow-ups)

The LLM only ever *proposes* actions (via tools in interviewer.py); this class
decides whether they're allowed. In particular, `ask_followup` is capped by a
hard per-question budget enforced here in Python — so the interview can never
get stuck in an infinite follow-up loop regardless of what the model wants.

Pure logic, no LiveKit / no I/O — unit-testable on its own.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

BANKS_DIR = Path(__file__).resolve().parent.parent / "question_banks"

# Order in which banks are asked. A real interview eases in, goes technical,
# Single unified bank file.
BANK_FILE = "interview.json"

# Follow-up budget PER CATEGORY, enforced in code (not via prompt). Overridden
# by the bank file's "followup_budget_by_category" if present.
DEFAULT_FOLLOWUP_BUDGET = {
    "introductory": 1,
    "behavioural": 1,
    "technical": 2,
    "scenario": 2,
}


@dataclass
class Question:
    id: str
    text: str
    category: str
    intent: str
    easy_explanation: str
    max_followups: int = 1


@dataclass
class AnswerRecord:
    question_id: str
    question: str
    category: str
    answer: str = ""
    followups: list[dict] = field(default_factory=list)  # [{question, answer}]


def load_questions(
    bank_file: str | None = None,
    limit: int | None = None,
) -> list[Question]:
    """Load the unified question bank into an ordered list.

    Each question's follow-up budget is derived from its CATEGORY via the
    bank's followup_budget_by_category map (behavioural=1, technical=2,
    scenario=2, ...), so limits are structural, not left to the LLM.

    limit caps the number of questions (handy for short test interviews);
    None = all.
    """
    path = BANKS_DIR / (bank_file or BANK_FILE)
    if not path.exists():
        logger.warning(f"Question bank not found: {path}")
        return []

    data = json.loads(path.read_text(encoding="utf-8"))
    budgets = {**DEFAULT_FOLLOWUP_BUDGET, **data.get("followup_budget_by_category", {})}
    items = data.get("questions", [])
    if limit is not None:
        items = items[:limit]

    questions: list[Question] = []
    for q in items:
        category = q.get("category", "technical")
        questions.append(
            Question(
                id=q["id"],
                text=q["text"],
                category=category,
                intent=q.get("intent", ""),
                easy_explanation=q.get("easy_explanation", q["text"]),
                max_followups=int(budgets.get(category, 1)),
            )
        )
    logger.info(
        f"Loaded {len(questions)} questions from {path.name}; "
        f"follow-up budgets: {budgets}"
    )
    return questions


class InterviewController:
    """State machine for one interview session."""

    def __init__(
        self,
        questions: list[Question],
        candidate_name: str | None = None,
    ):
        self.questions = questions
        self.candidate_name = candidate_name
        self.idx = 0                      # index of the CURRENT question
        self.followups_used = 0           # follow-ups spent on current question
        self.records: list[AnswerRecord] = [
            AnswerRecord(q.id, q.text, q.category) for q in questions
        ]
        # True once every question has been asked and we've moved past the last.
        self._finished = False

    # ---- current position -------------------------------------------------

    def current(self) -> Question | None:
        if 0 <= self.idx < len(self.questions):
            return self.questions[self.idx]
        return None

    def is_finished(self) -> bool:
        return self._finished or self.idx >= len(self.questions)

    def progress(self) -> str:
        return f"{min(self.idx + 1, len(self.questions))}/{len(self.questions)}"

    # ---- recording answers ------------------------------------------------

    def record_answer(self, text: str) -> None:
        """Attach the candidate's spoken answer to the current question (or the
        most recent follow-up on it, if one is open)."""
        q = self.current()
        if q is None:
            return
        rec = self.records[self.idx]
        if rec.followups and not rec.followups[-1].get("answer"):
            rec.followups[-1]["answer"] = text
        else:
            # Append to any partial answer (STT may finalize in pieces).
            rec.answer = (rec.answer + " " + text).strip() if rec.answer else text

    # ---- the follow-up gate (anti-loop) -----------------------------------

    def can_followup(self) -> bool:
        q = self.current()
        if q is None:
            return False
        return self.followups_used < q.max_followups

    def register_followup(self, followup_text: str) -> bool:
        """Record that a follow-up was asked. Returns False (and records
        nothing) if the budget for this question is already spent — the caller
        must then advance instead. This is the hard cap the LLM cannot bypass.
        """
        if not self.can_followup():
            logger.info(
                f"Follow-up DENIED for {self.current().id if self.current() else '?'} "
                f"(budget {self.followups_used}/{self.current().max_followups if self.current() else 0})"
            )
            return False
        self.followups_used += 1
        self.records[self.idx].followups.append(
            {"question": followup_text, "answer": ""}
        )
        logger.info(
            f"Follow-up #{self.followups_used} registered for {self.current().id}"
        )
        return True

    # ---- advancing --------------------------------------------------------

    def advance(self) -> Question | None:
        """Move to the next main question, resetting the follow-up budget.
        Returns the new current question, or None if the interview is over."""
        self.idx += 1
        self.followups_used = 0
        if self.idx >= len(self.questions):
            self._finished = True
            logger.info("Interview finished — all questions covered.")
            return None
        logger.info(f"Advanced to question {self.progress()}: {self.current().id}")
        return self.current()

    # ---- serialization for persistence + the final result ----------------

    def to_transcript(self) -> dict:
        """The final Q&A JSON the frontend renders and offers for download."""
        return {
            "candidate_name": self.candidate_name,
            "total_questions": len(self.questions),
            "completed": self.is_finished(),
            "qa": [
                {
                    "question_id": r.question_id,
                    "category": r.category,
                    "question": r.question,
                    "answer": r.answer,
                    "followups": r.followups,
                }
                for r in self.records
            ],
        }

    def state_snapshot(self) -> dict:
        """Minimal state for Redis persistence / resume."""
        return {
            "idx": self.idx,
            "followups_used": self.followups_used,
            "candidate_name": self.candidate_name,
            "question_ids": [q.id for q in self.questions],
            "records": [
                {
                    "question_id": r.question_id,
                    "question": r.question,
                    "category": r.category,
                    "answer": r.answer,
                    "followups": r.followups,
                }
                for r in self.records
            ],
        }

    @classmethod
    def restore(cls, questions: list[Question], snapshot: dict) -> "InterviewController":
        ctrl = cls(questions, candidate_name=snapshot.get("candidate_name"))
        ctrl.idx = snapshot.get("idx", 0)
        ctrl.followups_used = snapshot.get("followups_used", 0)
        for saved in snapshot.get("records", []):
            for rec in ctrl.records:
                if rec.question_id == saved["question_id"]:
                    rec.answer = saved.get("answer", "")
                    rec.followups = saved.get("followups", [])
                    break
        ctrl._finished = ctrl.idx >= len(questions)
        return ctrl
