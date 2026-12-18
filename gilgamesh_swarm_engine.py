#!/usr/bin/env python3
"""
Gilgamesh Multi-Agent Swarm Engine (v1.0)
A real, executable 7-call orchestration pipeline per cycle (5 specialists,
1 red-team adversary per round, 1 distiller) with:
- Parallel independent specialist execution (ThreadPoolExecutor)
- Structured 4-angle Red-Team Adversary critique & survival gate
- Persistent SQLite memory with anti-repetition recall
- Pluggable Gemini API backend (google-genai) + zero-dependency --demo mode
- Per-call token and cost logging for the live Gemini path
- Live Google Search grounding for the Scientist agent (google-genai)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sqlite3
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


@dataclass
class AgentOutput:
    agent_name: str
    role: str
    summary: str
    key_claims: List[str]
    evidence_or_sources: List[str]
    open_question: str


@dataclass
class RedTeamReport:
    round_number: int
    factual_attack: str
    logical_attack: str
    bias_attack: str
    practical_attack: str
    survived: bool
    required_condition: str


@dataclass
class CycleRecord:
    cycle_id: int
    timestamp: str
    goal: str
    specialist_outputs: List[AgentOutput]
    red_team_rounds: List[RedTeamReport]
    distilled_concept: str
    rejected_assumptions: List[str]
    creative_hook: str
    next_question: str


class SwarmMemory:
    """Persistent SQLite store for cycles, surviving concepts, and lessons."""

    def __init__(self, db_path: str = "swarm_memory.db") -> None:
        self.db_path = Path(db_path)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cycles (
                    cycle_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    goal TEXT NOT NULL,
                    distilled_concept TEXT NOT NULL,
                    rejected_assumptions TEXT NOT NULL,
                    creative_hook TEXT NOT NULL,
                    next_question TEXT NOT NULL,
                    full_payload TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def get_recent_context(self, limit: int = 5) -> List[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT cycle_id, timestamp, goal, distilled_concept,
                       rejected_assumptions, next_question
                FROM cycles
                ORDER BY cycle_id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "cycle_id": r["cycle_id"],
                "timestamp": r["timestamp"],
                "goal": r["goal"],
                "distilled_concept": r["distilled_concept"],
                "rejected_assumptions": json.loads(r["rejected_assumptions"]),
                "next_question": r["next_question"],
            }
            for r in rows
        ]

    def save_cycle(self, record: CycleRecord) -> int:
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                """
                INSERT INTO cycles (
                    timestamp, goal, distilled_concept,
                    rejected_assumptions, creative_hook, next_question, full_payload
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.timestamp,
                    record.goal,
                    record.distilled_concept,
                    json.dumps(record.rejected_assumptions, ensure_ascii=False),
                    record.creative_hook,
                    record.next_question,
                    json.dumps(asdict(record), ensure_ascii=False, indent=2),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)


class PayloadValidationError(ValueError):
    """The model returned JSON, but a field is missing or has the wrong type."""


class GeminiCallError(RuntimeError):
    """A Gemini call failed and must not be retried."""


class _RetryableResponseError(ValueError):
    """A transient response problem: empty, cut off, or not valid JSON."""


def _require_str(data: Dict[str, Any], key: str, agent: str, allow_empty: bool = False) -> str:
    value = data.get(key)
    if not isinstance(value, str):
        raise PayloadValidationError(
            f"{agent}: '{key}' must be a string, got {type(value).__name__}"
        )
    if not allow_empty and not value.strip():
        raise PayloadValidationError(f"{agent}: '{key}' must not be empty")
    return value


def _require_str_list(data: Dict[str, Any], key: str, agent: str) -> List[str]:
    value = data.get(key)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise PayloadValidationError(
            f"{agent}: '{key}' must be a list of strings, got {type(value).__name__}"
        )
    return value


def _require_bool(data: Dict[str, Any], key: str, agent: str) -> bool:
    value = data.get(key)
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    raise PayloadValidationError(
        f"{agent}: '{key}' must be a boolean, got {value!r}"
    )


class BaseLLMBackend:
    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        agent: str = "unknown",
        validator: Optional[Callable[[Dict[str, Any]], None]] = None,
        enable_search: bool = False,
    ) -> Dict[str, Any]:
        raise NotImplementedError


TRANSIENT_STATUS_CODES = frozenset({408, 409, 429, 500, 502, 503, 504})
FATAL_FINISH_REASONS = frozenset(
    {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII"}
)
MAX_ATTEMPTS = 3

# Gemini rejects or ignores Google Search when JSON mime type is requested, so the
# search call stays in plain-text mode and asks the model for JSON only in the prompt.
SEARCH_SYSTEM_SUFFIX = (
    "\n\nYou have a live Google Search tool. Use it to check the key figures and facts "
    "against current sources, and put the real source titles and URLs in "
    "evidence_or_sources. Return ONLY one valid JSON object with the requested keys. "
    "Do not wrap it in markdown fences or add text outside the JSON."
)
_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _loads_json_text(text: str) -> Any:
    return json.loads(_JSON_FENCE_RE.sub("", text.strip()))


def _sources_from_response(response: Any) -> List[str]:
    """Return the grounding source titles and URLs, as 'Title — URL' lines."""
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return []
    metadata = getattr(candidates[0], "grounding_metadata", None)
    chunks = getattr(metadata, "grounding_chunks", None) or []
    sources: List[str] = []
    for chunk in chunks:
        web = getattr(chunk, "web", None)
        if web is None:
            continue
        uri = getattr(web, "uri", None) or ""
        title = getattr(web, "title", None) or ""
        if uri:
            sources.append(f"{title} — {uri}" if title else uri)
    return sources


def _http_status(exc: BaseException) -> Optional[int]:
    for attr in ("code", "status_code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    return None


def _retry_delay_seconds(exc: BaseException, attempt: int) -> float:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is not None:
        try:
            raw = headers.get("retry-after") or headers.get("Retry-After")
            if raw is not None:
                return min(max(float(raw), 0.0), 60.0)
        except (TypeError, ValueError):
            pass
    return 1.5 * (2 ** attempt)


# Paid-tier list prices in USD per 1 million tokens (Google Gemini API,
# checked 2026-12-18). Output price includes thinking tokens.
MODEL_PRICES_PER_MILLION: Dict[str, Dict[str, float]] = {
    "gemini-3.5-flash-lite": {"input": 0.30, "cached_input": 0.03, "output": 2.50},
}


@dataclass
class CallUsage:
    agent: str
    attempt: int
    model: str
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    cost_usd: Optional[float]


def _estimate_cost_usd(
    model: str, input_tokens: int, cached_input_tokens: int, output_tokens: int
) -> Optional[float]:
    price = MODEL_PRICES_PER_MILLION.get(model)
    if price is None:
        return None
    input_tokens = max(input_tokens, 0)
    cached = min(max(cached_input_tokens, 0), input_tokens)
    uncached = input_tokens - cached
    return (
        uncached * price["input"]
        + cached * price["cached_input"]
        + max(output_tokens, 0) * price["output"]
    ) / 1_000_000


def _usage_from_response(response: Any) -> tuple:
    """Return (input, cached input, output) tokens; output includes thinking tokens."""
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return 0, 0, 0

    def _count(name: str) -> int:
        value = getattr(meta, name, None)
        return value if isinstance(value, int) else 0

    prompt = _count("prompt_token_count")
    cached = _count("cached_content_token_count")
    output = _count("candidates_token_count") + _count("thoughts_token_count")
    return prompt, cached, output


def summarize_usage(calls: List[CallUsage]) -> Dict[str, Any]:
    known_costs = [c.cost_usd for c in calls if c.cost_usd is not None]
    return {
        "calls": len(calls),
        "input_tokens": sum(c.input_tokens for c in calls),
        "cached_input_tokens": sum(c.cached_input_tokens for c in calls),
        "output_tokens": sum(c.output_tokens for c in calls),
        "cost_usd": sum(known_costs) if known_costs else None,
        "unpriced_calls": sum(1 for c in calls if c.cost_usd is None),
    }


def format_usage_line(calls: List[CallUsage]) -> str:
    summary = summarize_usage(calls)
    if not summary["calls"]:
        return "No Gemini calls recorded."
    cost = f"${summary['cost_usd']:.4f}" if summary["cost_usd"] is not None else "n/a"
    line = (
        f"{summary['calls']} call(s): {summary['input_tokens']:,} input tokens "
        f"({summary['cached_input_tokens']:,} cached), {summary['output_tokens']:,} output tokens, "
        f"estimated cost {cost}"
    )
    if summary["unpriced_calls"]:
        line += f" ({summary['unpriced_calls']} call(s) have no price for this model)"
    return line


def render_usage_markdown(calls: List[CallUsage]) -> str:
    lines = ["## 4. Token Usage & Cost", ""]
    if not calls:
        lines.append("No Gemini calls recorded.")
        return "\n".join(lines)
    lines.append("| # | Agent | Attempt | Input tokens | Cached input | Output tokens | Cost (USD) |")
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for index, call in enumerate(calls, 1):
        cost = f"{call.cost_usd:.6f}" if call.cost_usd is not None else "n/a"
        lines.append(
            f"| {index} | {call.agent} | {call.attempt} | {call.input_tokens:,} | "
            f"{call.cached_input_tokens:,} | {call.output_tokens:,} | {cost} |"
        )
    lines.append("")
    lines.append(f"- **Total:** {format_usage_line(calls)}")
    lines.append(
        "- **Note:** Prices are Google Gemini API paid-tier list prices "
        "(USD per 1M tokens, checked 2026-12-18); output includes thinking tokens. "
        "Failed attempts that returned a response are included."
    )
    return "\n".join(lines)


class GeminiBackend(BaseLLMBackend):
    """Uses the official google-genai SDK with structured JSON output."""

    def __init__(
        self,
        model: str = "gemini-3.5-flash-lite",
        timeout_ms: int = 120_000,
        max_output_tokens: int = 4096,
    ) -> None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY environment variable is not set. "
                "Export GEMINI_API_KEY or run with --demo."
            )
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise RuntimeError(
                "Install the SDK first: pip install google-genai"
            ) from exc

        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )
        self._types = types
        self._model = model
        self._max_output_tokens = max_output_tokens
        self.usage: List[CallUsage] = []
        self.search_sources: List[str] = []

    def _record_usage(self, agent: str, attempt: int, response: Any) -> None:
        input_tokens, cached_tokens, output_tokens = _usage_from_response(response)
        self.usage.append(
            CallUsage(
                agent=agent,
                attempt=attempt,
                model=self._model,
                input_tokens=input_tokens,
                cached_input_tokens=cached_tokens,
                output_tokens=output_tokens,
                cost_usd=_estimate_cost_usd(
                    self._model, input_tokens, cached_tokens, output_tokens
                ),
            )
        )

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        agent: str = "unknown",
        validator: Optional[Callable[[Dict[str, Any]], None]] = None,
        enable_search: bool = False,
    ) -> Dict[str, Any]:
        last_error: Any = None
        attempts_made = 0
        for attempt in range(MAX_ATTEMPTS):
            attempts_made = attempt + 1
            try:
                config_kwargs: Dict[str, Any] = {
                    "system_instruction": (
                        system_prompt + SEARCH_SYSTEM_SUFFIX
                        if enable_search else system_prompt
                    ),
                    "temperature": 0.4,
                    "max_output_tokens": self._max_output_tokens,
                }
                if enable_search:
                    config_kwargs["tools"] = [
                        self._types.Tool(google_search=self._types.GoogleSearch())
                    ]
                else:
                    config_kwargs["response_mime_type"] = "application/json"
                response = self._client.models.generate_content(
                    model=self._model,
                    contents=user_prompt,
                    config=self._types.GenerateContentConfig(**config_kwargs),
                )
                # Record tokens before any validation, because the call was billed.
                self._record_usage(agent, attempts_made, response)
                if enable_search:
                    for source in _sources_from_response(response):
                        if source not in self.search_sources:
                            self.search_sources.append(source)
                feedback = getattr(response, "prompt_feedback", None)
                block_reason = getattr(feedback, "block_reason", None)
                if block_reason:
                    raise GeminiCallError(
                        f"Gemini call for agent '{agent}' was blocked ({block_reason})."
                    )
                candidates = getattr(response, "candidates", None) or []
                finish_reason = getattr(candidates[0], "finish_reason", None) if candidates else None
                finish_name = getattr(finish_reason, "name", None) or (
                    str(finish_reason) if finish_reason else ""
                )
                if finish_name.upper() in FATAL_FINISH_REASONS:
                    raise GeminiCallError(
                        f"Gemini call for agent '{agent}' stopped: finish_reason={finish_name}."
                    )
                text = getattr(response, "text", None)
                if not text:
                    raise _RetryableResponseError(
                        f"empty response text (finish_reason={finish_name or 'unknown'})"
                    )
                try:
                    data = _loads_json_text(text)
                except json.JSONDecodeError as exc:
                    raise _RetryableResponseError(f"invalid JSON: {exc}") from exc
                if not isinstance(data, dict):
                    raise _RetryableResponseError(
                        f"response JSON is {type(data).__name__}, expected an object"
                    )
                if validator is not None:
                    validator(data)
                return data
            except GeminiCallError:
                raise
            except Exception as exc:
                last_error = exc
                retryable = isinstance(
                    exc, (_RetryableResponseError, PayloadValidationError, ValueError)
                )
                if not retryable:
                    status = _http_status(exc)
                    if status is not None:
                        retryable = status in TRANSIENT_STATUS_CODES
                    else:
                        name = type(exc).__name__.lower()
                        retryable = any(
                            token in name
                            for token in ("timeout", "connection", "transport", "network")
                        )
                if not retryable or attempt == MAX_ATTEMPTS - 1:
                    break
                time.sleep(_retry_delay_seconds(exc, attempt))
        raise GeminiCallError(
            f"Gemini call failed for agent '{agent}' after {attempts_made} attempt(s): {last_error}"
        ) from last_error


class DemoBackend(BaseLLMBackend):
    """Zero-dependency local test backend to verify full swarm execution."""

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        agent: str = "unknown",
        validator: Optional[Callable[[Dict[str, Any]], None]] = None,
        enable_search: bool = False,
    ) -> Dict[str, Any]:
        if "Historian" in system_prompt:
            return {
                "summary": "From Gilgamesh (~2100 BC) to modern space telescopes, fear of impermanence drove externalized memory systems.",
                "key_claims": [
                    "Mesopotamian cuneiform turned fragile oral memory into durable records.",
                    "Institutions that institutionalized critique (Alexandria, House of Wisdom) outlasted closed dogmas."
                ],
                "evidence_or_sources": ["Epic of Gilgamesh (Standard Babylonian Version)", "History of Mesopotamian literacy"],
                "open_question": "Which archival mechanisms actually survive civilizational collapse?"
            }
        if "Scientist" in system_prompt:
            return {
                "summary": "Verified astrophysics and geology show structured energy release drives complexity, not raw destruction.",
                "key_claims": [
                    "NGC 2207 & IC 2163 (~120M light-years away) form stars at a combined rate equivalent to ~24 Sun-sized stars/year during gravitational interaction.",
                    "Post-glacial sea-level rise (~120m below present ~21,000 years ago) unfolded over millennia, with rapid surges like Meltwater Pulse 1A (~14,650-14,300 years ago, >40 mm/yr)."
                ],
                "evidence_or_sources": ["NASA Webb/Hubble Release (Oct 2024)", "NASA Chandra NGC 2207 (2014)", "Deschamps et al. 2012 (Nature)", "Lambeck et al. 2014 (PNAS)"],
                "open_question": "What quantitative threshold separates constructive turbulence from destructive dissipation?"
            }
        if "Philosopher" in system_prompt:
            return {
                "summary": "Tools scale speed, but meaning requires explicit constraints and human accountability.",
                "key_claims": [
                    "Solving equations faster is not equivalent to choosing worthy objectives.",
                    "Every scientific instrument encodes a hidden philosophical question about what matters."
                ],
                "evidence_or_sources": ["Kant (Critique of Pure Reason)", "Aristotle (Nicomachean Ethics)"],
                "open_question": "What decision criteria should remain strictly human even when AI outperforms on analysis?"
            }
        if "Engineer" in system_prompt:
            return {
                "summary": "Replace single-chat roleplay with isolated agent calls, persistent SQLite/Vector memory, and deterministic verification gates.",
                "key_claims": [
                    "Parallel execution prevents cross-agent anchoring bias.",
                    "Schema-enforced JSON outputs allow automated red-team scoring and storage."
                ],
                "evidence_or_sources": ["Multi-agent DAG orchestration patterns", "SQLite ACID persistence"],
                "open_question": "What is the minimum viable latency/cost budget per research cycle?"
            }
        if "Contextualizer" in system_prompt:
            return {
                "summary": "The system must work reliably for a solo founder in Egypt with standard hardware and intermittent connectivity.",
                "key_claims": [
                    "Local-first SQLite storage avoids cloud lock-in and works offline.",
                    "Arabic/Egyptian audience outputs must strip jargon while preserving scientific rigor."
                ],
                "evidence_or_sources": ["Local-first software architecture", "MENA creator production constraints"],
                "open_question": "How does each cycle directly ship a publishable asset within 24 hours?"
            }
        if "Adversary" in system_prompt:
            return {
                "factual_attack": "Pop-science claims like 'histone H4 is only ~98% identical in humans and chimps' (that figure is human vs pea) or 'a single 120m flood 11,000 years ago' (the sea stood ~120m lower ~21,000 years ago, and Meltwater Pulse 1A ran ~14,650-14,300 years ago) fail peer review and must be corrected.",
                "logical_attack": "Equating multi-agent prompt chaining with superintelligence (ASI) is a category error.",
                "bias_attack": "Romanticizing 'collision creates stars' ignores collisions that sterilize or destroy systems without stabilizing structure.",
                "practical_attack": "Running 7 heavy calls manually every day creates operational fatigue unless automated in code.",
                "survived": True,
                "required_condition": "Frame the system as an evidence-gated research & production engine, and require primary-source verification for every metric."
            }
        if "Distiller" in system_prompt:
            return {
                "distilled_concept": "Structured Collision Engine: Independent specialist research + mandatory adversarial falsification + persistent memory produces verifiable breakthroughs without AI sycophancy.",
                "rejected_assumptions": [
                    "Single-chat roleplay equals multi-agent intelligence",
                    "Chaining prompts creates Artificial Superintelligence",
                    "Unverified pop-science numbers are acceptable for dramatic effect"
                ],
                "creative_hook": "الفوضى لوحدها بتدمر.. النظام اللي بيختبر الفكرة قبل ما يصدقها هو اللي بيخلق.",
                "next_question": "Which primary scientific datasets should be connected as live tools for the Scientist agent in Cycle 2?"
            }
        return {"summary": "OK", "key_claims": [], "evidence_or_sources": [], "open_question": ""}


SPECIALIST_ROLES: Dict[str, str] = {
    "Historian": (
        "You are The Historian. Identify structural historical patterns from 2100 BC "
        "(Epic of Gilgamesh) to modern science. Never list trivia; extract recurring mechanisms. "
        "Return JSON with keys: summary, key_claims (list), evidence_or_sources (list), open_question."
    ),
    "Scientist": (
        "You are The Scientist. Ground every claim in peer-reviewed science, NASA/official data, "
        "and exact figures. Flag pop-science myths explicitly. Never invent numbers. "
        "When a live web search tool is available, use it to check each figure and put the "
        "real source titles and URLs in evidence_or_sources. "
        "Return JSON with keys: summary, key_claims (list), evidence_or_sources (list), open_question."
    ),
    "Philosopher": (
        "You are The Philosopher. Expose hidden assumptions, define terms rigorously, and surface "
        "ethical or epistemic limits that empirical data alone cannot resolve. "
        "Return JSON with keys: summary, key_claims (list), evidence_or_sources (list), open_question."
    ),
    "Engineer": (
        "You are The Engineer. Convert abstract ideas into concrete architecture, failure modes, "
        "and executable steps runnable within 24 hours. "
        "Return JSON with keys: summary, key_claims (list), evidence_or_sources (list), open_question."
    ),
    "Contextualizer": (
        "You are The Contextualizer. Anchor ideas in geography, biology, and real-world constraints "
        "for a builder operating in Egypt / MENA with global reach. "
        "Return JSON with keys: summary, key_claims (list), evidence_or_sources (list), open_question."
    ),
}

ADVERSARY_PROMPT = (
    "You are The Adversary (Red Team). Attack the combined specialist claims from 4 strict angles: "
    "1) Factual accuracy, 2) Logical consistency, 3) Anthropomorphic/hype bias, 4) Practical execution risk. "
    "Return JSON with keys: factual_attack, logical_attack, bias_attack, practical_attack, "
    "survived (boolean), required_condition (string)."
)

DISTILLER_PROMPT = (
    "You are The Orchestrator & Creator Distiller. Synthesize the specialist findings and Red-Team "
    "conditions into ONE sharp, falsifiable concept, a list of rejected assumptions, ONE Egyptian Arabic "
    "golden hook sentence, and ONE concrete next question. "
    "Return JSON with keys: distilled_concept, rejected_assumptions (list), creative_hook, next_question."
)


class GilgameshSwarmOrchestrator:
    def __init__(
        self,
        backend: BaseLLMBackend,
        memory: SwarmMemory,
        red_team_rounds: int = 1,
        scientist_search: bool = True,
    ) -> None:
        self.backend = backend
        self.memory = memory
        self.red_team_rounds = max(1, min(red_team_rounds, 3))
        self.scientist_search = scientist_search

    @staticmethod
    def _build_specialist(name: str, raw: Dict[str, Any]) -> AgentOutput:
        return AgentOutput(
            agent_name=name,
            role=name,
            summary=_require_str(raw, "summary", name),
            key_claims=_require_str_list(raw, "key_claims", name),
            evidence_or_sources=_require_str_list(raw, "evidence_or_sources", name),
            open_question=_require_str(raw, "open_question", name, allow_empty=True),
        )

    def _build_red_team(self, round_number: int, raw: Dict[str, Any]) -> RedTeamReport:
        return RedTeamReport(
            round_number=round_number,
            factual_attack=_require_str(raw, "factual_attack", "Adversary", allow_empty=True),
            logical_attack=_require_str(raw, "logical_attack", "Adversary", allow_empty=True),
            bias_attack=_require_str(raw, "bias_attack", "Adversary", allow_empty=True),
            practical_attack=_require_str(raw, "practical_attack", "Adversary", allow_empty=True),
            survived=_require_bool(raw, "survived", "Adversary"),
            required_condition=_require_str(raw, "required_condition", "Adversary", allow_empty=True),
        )

    def _run_specialist(self, name: str, sys_prompt: str, goal: str, past_context: str) -> AgentOutput:
        user_prompt = (
            f"OBJECTIVE: {goal}\n\n"
            f"PRIOR MEMORY CONTEXT (avoid repeating rejected assumptions):\n{past_context}\n\n"
            f"Execute your independent analysis as {name}."
        )
        use_search = name == "Scientist" and self.scientist_search
        search_sources = getattr(self.backend, "search_sources", None)
        if use_search and isinstance(search_sources, list):
            search_sources.clear()
        raw = self.backend.generate_json(
            sys_prompt,
            user_prompt,
            agent=name,
            validator=lambda data: self._build_specialist(name, data),
            enable_search=use_search,
        )
        output = self._build_specialist(name, raw)
        if use_search and isinstance(search_sources, list) and search_sources:
            for source in search_sources:
                if source not in output.evidence_or_sources:
                    output.evidence_or_sources.append(source)
            search_sources.clear()
        return output

    def _run_specialists(self, goal: str, past_context: str) -> List[AgentOutput]:
        specialist_outputs: List[AgentOutput] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(SPECIALIST_ROLES)) as pool:
            futures = {
                pool.submit(self._run_specialist, name, prompt, goal, past_context): name
                for name, prompt in SPECIALIST_ROLES.items()
            }
            for future in concurrent.futures.as_completed(futures):
                try:
                    specialist_outputs.append(future.result())
                except Exception:
                    for pending in futures:
                        pending.cancel()
                    raise

        order = list(SPECIALIST_ROLES.keys())
        specialist_outputs.sort(key=lambda x: order.index(x.agent_name))
        return specialist_outputs

    def run_cycle(self, goal: str) -> CycleRecord:
        past_cycles = self.memory.get_recent_context(limit=5)
        past_context = json.dumps(past_cycles, ensure_ascii=False, indent=2) if past_cycles else "None yet."

        revision_note = ""
        specialist_outputs: List[AgentOutput] = []
        serialized_inputs = ""
        red_team_reports: List[RedTeamReport] = []

        # Survival gate: a rejected concept goes back to the specialists with the
        # Red Team's demands, up to red_team_rounds total attacks.
        for r in range(1, self.red_team_rounds + 1):
            specialist_outputs = self._run_specialists(goal, past_context + revision_note)
            serialized_inputs = json.dumps([asdict(o) for o in specialist_outputs], ensure_ascii=False, indent=2)
            rt_prompt = (
                f"OBJECTIVE: {goal}\n"
                f"ROUND: {r} of {self.red_team_rounds}\n"
                f"SPECIALIST OUTPUTS:\n{serialized_inputs}"
            )
            rt_raw = self.backend.generate_json(
                ADVERSARY_PROMPT,
                rt_prompt,
                agent="Adversary",
                validator=lambda data: self._build_red_team(r, data),
            )
            report = self._build_red_team(r, rt_raw)
            red_team_reports.append(report)
            if report.survived:
                break
            revision_note = (
                f"\n\nREVISION REQUIRED AFTER RED-TEAM ROUND {r}. "
                f"Fix these attacks: factual={report.factual_attack}; logical={report.logical_attack}; "
                f"bias={report.bias_attack}; practical={report.practical_attack}. "
                f"Condition to survive: {report.required_condition}"
            )

        survived = bool(red_team_reports) and red_team_reports[-1].survived
        if survived:
            distill_prompt = (
                f"OBJECTIVE: {goal}\n"
                f"SPECIALIST OUTPUTS:\n{serialized_inputs}\n\n"
                f"RED TEAM REPORTS:\n{json.dumps([asdict(rt) for rt in red_team_reports], ensure_ascii=False, indent=2)}"
            )
            def _validate_distiller(data: Dict[str, Any]) -> None:
                _require_str(data, "distilled_concept", "Distiller")
                _require_str_list(data, "rejected_assumptions", "Distiller")
                _require_str(data, "creative_hook", "Distiller", allow_empty=True)
                _require_str(data, "next_question", "Distiller")

            distilled = self.backend.generate_json(
                DISTILLER_PROMPT,
                distill_prompt,
                agent="Distiller",
                validator=_validate_distiller,
            )
            distilled_concept = _require_str(distilled, "distilled_concept", "Distiller")
            rejected_assumptions = _require_str_list(distilled, "rejected_assumptions", "Distiller")
            creative_hook = _require_str(distilled, "creative_hook", "Distiller", allow_empty=True)
            next_question = _require_str(distilled, "next_question", "Distiller")
        else:
            last = red_team_reports[-1]
            distilled_concept = "REJECTED BY RED TEAM — no concept distilled."
            rejected_assumptions = [
                "All specialist claims in this cycle failed the survival gate."
            ]
            creative_hook = ""
            next_question = (
                f"Re-run this goal after fixing: {last.required_condition}"
                if last.required_condition else "Re-run this goal with stronger evidence."
            )

        record = CycleRecord(
            cycle_id=0,
            timestamp=datetime.now(timezone.utc).isoformat(),
            goal=goal,
            specialist_outputs=specialist_outputs,
            red_team_rounds=red_team_reports,
            distilled_concept=distilled_concept,
            rejected_assumptions=rejected_assumptions,
            creative_hook=creative_hook,
            next_question=next_question,
        )
        record.cycle_id = self.memory.save_cycle(record)
        return record


def render_markdown_report(
    record: CycleRecord, usage: Optional[List[CallUsage]] = None
) -> str:
    lines = [
        f"# Swarm Cycle #{record.cycle_id}",
        f"- **Timestamp (UTC):** {record.timestamp}",
        f"- **Goal:** {record.goal}",
        "",
        "## 1. Parallel Specialist Findings",
    ]
    for s in record.specialist_outputs:
        lines.append(f"### {s.agent_name}")
        lines.append(f"- **Summary:** {s.summary}")
        for c in s.key_claims:
            lines.append(f"  - Claim: {c}")
        lines.append(f"- **Sources:** {', '.join(s.evidence_or_sources)}")
        lines.append(f"- **Open Question:** {s.open_question}")
        lines.append("")

    gate_passed = bool(record.red_team_rounds) and record.red_team_rounds[-1].survived
    lines.append("## 2. Adversarial Red-Team Gate")
    lines.append(f"- **Gate result:** {'SURVIVED' if gate_passed else 'REJECTED — concept not distilled'}")
    for rt in record.red_team_rounds:
        status = "SURVIVED (with conditions)" if rt.survived else "REJECTED"
        lines.extend([
            f"### Round {rt.round_number} [{status}]",
            f"- **Factual Attack:** {rt.factual_attack}",
            f"- **Logical Attack:** {rt.logical_attack}",
            f"- **Bias Attack:** {rt.bias_attack}",
            f"- **Practical Attack:** {rt.practical_attack}",
            f"- **Condition:** {rt.required_condition}",
            "",
        ])

    lines.extend([
        "## 3. Distilled Concept & Creative Output",
        f"- **Concept:** {record.distilled_concept}",
        f"- **Golden Hook (AR):** {record.creative_hook}",
        "- **Rejected Assumptions:**",
        *[f"  - {item}" for item in record.rejected_assumptions],
        f"- **Next Cycle Question:** {record.next_question}",
    ])
    if usage is not None:
        lines.append("")
        lines.append(render_usage_markdown(usage))
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a Gilgamesh Multi-Agent Swarm cycle.")
    parser.add_argument(
        "--goal",
        default="Build an evidence-verified encyclopedic narrative connecting Gilgamesh to JWST NGC 2207 & IC 2163.",
        help="Single cycle objective.",
    )
    parser.add_argument("--db", default="swarm_memory.db", help="Path to SQLite memory DB.")
    parser.add_argument("--model", default="gemini-3.5-flash-lite", help="Gemini model name.")
    parser.add_argument("--rounds", type=int, default=1, help="Red-team attack rounds (1-3).")
    parser.add_argument(
        "--search",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Let the Scientist agent use live Google Search (default: on; use --no-search to turn it off).",
    )
    parser.add_argument("--demo", action="store_true", help="Run zero-dependency local demo mode.")
    parser.add_argument("--out", default="", help="Optional path to save Markdown cycle report.")
    args = parser.parse_args()

    backend: BaseLLMBackend = DemoBackend() if args.demo else GeminiBackend(model=args.model)
    memory = SwarmMemory(db_path=args.db)
    orchestrator = GilgameshSwarmOrchestrator(
        backend=backend,
        memory=memory,
        red_team_rounds=args.rounds,
        scientist_search=args.search,
    )

    try:
        record = orchestrator.run_cycle(args.goal)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    report = render_markdown_report(record, usage=getattr(backend, "usage", None))
    print(report)

    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"\n[Saved report to {args.out}]")

    return 0


if __name__ == "__main__":
    sys.exit(main())
