#!/usr/bin/env python3
"""
Run one live Gemini swarm cycle and save the report as a Markdown file.

Usage:
    export GEMINI_API_KEY="your-key"
    python3 files/run_gilgamesh_live.py --goal "Your goal" --rounds 2

The report is saved to --out, or to gilgamesh_report_<UTC time>.md in the
current folder when --out is not given. The report includes a token and cost
section for the cycle.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gilgamesh_swarm_engine import (  # noqa: E402
    GilgameshSwarmOrchestrator,
    GeminiBackend,
    SwarmMemory,
    format_usage_line,
    render_markdown_report,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one live Gemini swarm cycle and save a Markdown report.")
    parser.add_argument(
        "--goal",
        default="Build an evidence-verified encyclopedic narrative connecting Gilgamesh to JWST NGC 2207 & IC 2163.",
        help="Single cycle objective.",
    )
    parser.add_argument("--db", default="swarm_memory.db", help="Path to SQLite memory DB.")
    parser.add_argument("--model", default="gemini-3.5-flash-lite", help="Gemini model name.")
    parser.add_argument("--rounds", type=int, default=2, help="Red-team attack rounds (1-3).")
    parser.add_argument(
        "--search",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Let the Scientist agent use live Google Search (default: on; use --no-search to turn it off).",
    )
    parser.add_argument("--out", default="", help="Optional path for the Markdown report.")
    args = parser.parse_args()

    try:
        backend = GeminiBackend(model=args.model)
    except RuntimeError as exc:
        print(f"Setup problem: {exc}", file=sys.stderr)
        return 2

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_path = Path(args.out) if args.out else Path(f"gilgamesh_report_{stamp}.md")

    memory = SwarmMemory(db_path=args.db)
    orchestrator = GilgameshSwarmOrchestrator(
        backend=backend,
        memory=memory,
        red_team_rounds=args.rounds,
        scientist_search=args.search,
    )

    print(
        f"Running live cycle with model {backend._model} "
        f"({orchestrator.red_team_rounds} red-team round(s), "
        f"Scientist web search {'on' if args.search else 'off'})..."
    )
    try:
        record = orchestrator.run_cycle(args.goal)
    except RuntimeError as exc:
        print(f"Live run FAILED: {exc}", file=sys.stderr)
        return 1

    report = render_markdown_report(record, usage=backend.usage)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")

    survived = bool(record.red_team_rounds) and record.red_team_rounds[-1].survived
    print(f"Cycle #{record.cycle_id} done. Red-team gate: {'SURVIVED' if survived else 'REJECTED'}")
    print(f"Tokens & cost: {format_usage_line(backend.usage)}")
    print(f"Saved report to {out_path.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
