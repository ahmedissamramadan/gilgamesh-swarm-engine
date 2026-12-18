# Gilgamesh Swarm Engine

A Python engine that runs a 7-call reasoning cycle on Gemini. Five specialist agents answer in parallel, an Adversary attacks the result from four sides, and a Distiller writes one next step. It also has a free demo mode that needs no API key.

## Files

- `gilgamesh_swarm_engine.py` - the engine: live Gemini mode and local demo mode.
- `check_gemini.py` - one live Scientist call, to test your key and setup.
- `run_gilgamesh_live.py` - runs one full live cycle and saves a Markdown report.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install google-genai
export GEMINI_API_KEY="your-key-here"
```

## Run the demo (no key, no cost)

```bash
python3 gilgamesh_swarm_engine.py --demo
```

## Test the live path with one call

```bash
python3 check_gemini.py              # web search on (default)
python3 check_gemini.py --no-search  # web search off
```

## Run a full live cycle

```bash
python3 run_gilgamesh_live.py --goal "Your goal here" --rounds 2 --out report.md
python3 run_gilgamesh_live.py --goal "Your goal here" --no-search --out report.md
```

The engine and both runner scripts take `--search` / `--no-search` (default on). The engine also takes `--rounds` (1-3) and `--model`. The default model is `gemini-3.5-flash-lite`.

## What the Scientist search does

The Scientist call uses Gemini's Google Search grounding. The real source titles and URLs are added to the Scientist's `evidence_or_sources`. The reply is still checked as JSON. Other agents do not search.

## Cost

Each call logs tokens and an estimated cost in USD (0.30 per 1M input tokens, 0.03 for cached input, 2.50 for output). Google can bill search grounding as a separate fee.

## Status

The engine was checked with fake replies and in demo mode. It was not run against the real Gemini API yet, because no key was available. Run `check_gemini.py` first.
