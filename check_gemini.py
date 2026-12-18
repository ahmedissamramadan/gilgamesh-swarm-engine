#!/usr/bin/env python3
"""
One-call live check for the Gemini path used by gilgamesh_swarm_engine.py.

Usage:
    export GEMINI_API_KEY="your-key"
    python3 files/check_gemini.py              # search on (default)
    python3 files/check_gemini.py --no-search  # search off

Exit codes: 0 = reply valid, 1 = Gemini call or reply check failed, 2 = setup problem.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gilgamesh_swarm_engine import (  # noqa: E402
    SPECIALIST_ROLES,
    GeminiBackend,
    GeminiCallError,
    format_usage_line,
    _require_str,
    _require_str_list,
)

TEST_PROMPT = (
    "OBJECTIVE: In one short sentence, state why the sky is blue.\n\n"
    "Execute your independent analysis as Scientist."
)


def validate_scientist(data: Dict[str, Any]) -> None:
    _require_str(data, "summary", "Scientist")
    _require_str_list(data, "key_claims", "Scientist")
    _require_str_list(data, "evidence_or_sources", "Scientist")
    _require_str(data, "open_question", "Scientist", allow_empty=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="One-call live check for the Gemini path used by the swarm engine."
    )
    parser.add_argument(
        "--search",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Let the Scientist agent use live Google Search (default: on; use --no-search to turn it off).",
    )
    args = parser.parse_args(argv)

    try:
        backend = GeminiBackend()
    except RuntimeError as exc:
        print(f"Setup problem: {exc}", file=sys.stderr)
        return 2

    try:
        data = backend.generate_json(
            SPECIALIST_ROLES["Scientist"],
            TEST_PROMPT,
            agent="Scientist",
            validator=validate_scientist,
            enable_search=args.search,
        )
    except GeminiCallError as exc:
        print(f"Live check FAILED: {exc}", file=sys.stderr)
        return 1

    print("Live check OK")
    print(f"- Model: {backend._model}")
    print(f"- Summary: {data['summary']}")
    print(f"- Key claims: {len(data['key_claims'])}")
    print(f"- Sources: {len(data['evidence_or_sources'])}")
    print(f"- Live search: {'on' if args.search else 'off'}")
    if args.search:
        sources = getattr(backend, "search_sources", [])
        print(f"- Live search sources: {len(sources)}")
        for source in sources[:5]:
            print(f"  - {source}")
    print(f"- Open question: {data['open_question'] or '(empty)'}")
    print(f"- Tokens & cost: {format_usage_line(backend.usage)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
