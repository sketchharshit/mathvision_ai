"""
Analyze logged interactions to see what real users are asking, and where
the solver is failing — this is the practical "learning from usage" loop
for MathVision AI.

Run:
    python analyze_interactions.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "core"))

from interaction_logger import load_interactions, summarize_interactions


def main():
    stats = summarize_interactions()
    print("=== MathVision AI — Usage Summary ===\n")
    print(f"Total questions asked: {stats.get('total', 0)}")
    if stats.get("total", 0) == 0:
        print("No interactions logged yet. Ask some questions through the web UI first.")
        return

    print(f"Error rate: {stats['error_rate'] * 100:.1f}%\n")
    print("By problem type:")
    for ptype, count in sorted(stats["by_type"].items(), key=lambda x: -x[1]):
        print(f"  {ptype}: {count}")

    print("\n=== Failed questions (worth improving math_solver.py for) ===")
    records = load_interactions()
    failures = [r for r in records if r.get("error")]
    for r in failures[-20:]:  # show the most recent 20
        print(f"  [{r['source']}] \"{r['question']}\" -> {r['error']}")

    if not failures:
        print("  None yet — nice.")

    print(f"\nFull log: {Path(__file__).resolve().parent / 'data' / 'interactions.jsonl'}")
    print("Tip: once you have a few hundred+ real questions logged, you can feed this "
          "file into fine_tune.py (from the earlier agentic model project) to fine-tune "
          "an open-source LLM specifically on the kinds of questions your real users ask.")


if __name__ == "__main__":
    main()
