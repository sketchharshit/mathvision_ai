"""
Interaction Logger — MathVision AI
====================================
Every question the system is asked (via text or image) gets logged here.
This is how the system "learns from users over time" in a practical,
honest sense: it's not live neural weight updates (that would need GPU
infra and careful safeguards against bad data), but a continuously growing
dataset of real usage that can be:
  1. Reviewed to see what kinds of problems people actually ask
  2. Used to expand math_solver.py's pattern coverage for problem types
     it currently handles poorly
  3. Fed into fine_tune.py to actually fine-tune an open-source LLM on
     real user question patterns, on top of the symbolic solving this
     system already does correctly

This keeps a clear separation: math_solver.py's SYMBOLIC answers are always
exactly correct (it's real computation, not guessing) — logging doesn't
touch that. Logging only builds a knowledge base of QUESTION PATTERNS for
future improvement, it never lets unverified data silently change how
current answers are computed.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

LOG_PATH = Path(__file__).resolve().parent.parent / "data" / "interactions.jsonl"


def log_interaction(question: str, source: str, problem_type: str,
                     final_answer: str, error: str | None = None,
                     ocr_raw_text: str | None = None) -> None:
    """Append one interaction record. Never raises — logging failures
    should never break the user-facing answer."""
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "question": question,
            "source": source,  # "text" or "image"
            "ocr_raw_text": ocr_raw_text,
            "problem_type": problem_type,
            "final_answer": final_answer,
            "error": error,
        }
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"(Warning: could not log interaction: {e})")


def load_interactions() -> list[dict]:
    if not LOG_PATH.exists():
        return []
    records = []
    with LOG_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def summarize_interactions() -> dict:
    """Quick stats: how many questions, by type, error rate — useful for
    seeing where the solver needs improvement."""
    records = load_interactions()
    if not records:
        return {"total": 0}
    from collections import Counter
    by_type = Counter(r["problem_type"] for r in records)
    errors = sum(1 for r in records if r.get("error"))
    return {
        "total": len(records),
        "by_type": dict(by_type),
        "error_count": errors,
        "error_rate": round(errors / len(records), 3),
    }


if __name__ == "__main__":
    stats = summarize_interactions()
    print(json.dumps(stats, indent=2))
