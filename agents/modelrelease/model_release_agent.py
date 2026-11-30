"""AI model release research agent, built with Pydantic AI (tested on 2.76).

Tracks open-source and proprietary AI model releases: release dates, benchmark
data, community sentiment, and ideas for models that don't exist yet. Findings
are kept in a JSON store so later runs only pay for what is new or stale.

Install:
    pip install "pydantic-ai-slim[anthropic,openai,duckduckgo,web-fetch]" httpx
    pip install "fasta2a[pydantic-ai]" uvicorn        # only for --serve (A2A)

Credentials (env):
    ANTHROPIC_API_KEY (or another provider key with --model)
    REDDIT_CLIENT_ID / REDDIT_CLIENT_SECRET   optional; web search is the fallback
    HF_TOKEN                                  optional

Models:
    --model takes a Pydantic AI model string (anthropic:claude-opus-5-5, openai:gpt-5.6, ...)
    or gateway:<model id> for an OpenAI-compatible gateway (LiteLLM, OpenRouter, vLLM, ...):
    MODEL_GATEWAY_URL      gateway base URL, e.g. http://localhost:4000/v1 (or --gateway-url)
    MODEL_GATEWAY_API_KEY  optional bearer token
    MODEL_GATEWAY_OUTPUT   auto | native | tool | prompted (or --gateway-output)
    --list-models prints what the gateway serves. A2A requests may set "model" too
    (restrict with --allowed-models).

Modes:
    full      Research every notable release in the window, with all fields.
    discover  Only models not already in the store. Known ones are skipped.
    refresh   No discovery. Update chosen fields (sentiment, benchmarks and/or
              rankings) of stored models using a small agent, schema and prompt.
    rankings  No model calls. Print per-category rankings computed from the store.

Each model gets a category, evidence-backed strengths ("performs well in"),
published leaderboard positions, and a family/version so releases of the same
line (Claude Opus 5 -> 5.5) can be compared. Benchmark results, leaderboard
positions and sentiment keep a dated history, so reports can show what changed.

Rankings are per capability (coding, agentic, reasoning, ...) and use only
independent results: two models are compared only on the same benchmark run the
same way, or the same leaderboard. Developer-reported scores are shown as
unverified claims and never move a rank; models without enough independent
evidence are listed as unranked rather than as leaders. Stores written by older
versions of this script are upgraded on load (no model calls).

Typical schedule:
    # one-off backfill: last 12 months, researched in 3-month chunks
    python model_release_agent.py --mode full --months 12 --chunk-months 3

    # weekly (cron: 0 6 * * 1): new models from the last month only
    python model_release_agent.py --mode discover --months 1

    # daily (cron: 0 7 * * *): sentiment for models not refreshed in 7 days
    python model_release_agent.py --mode refresh --fields sentiment --stale-days 7

    # weekly: leaderboard positions move, so refresh them
    python model_release_agent.py --mode refresh --fields rankings --stale-days 7

    # any time, free: current rankings by category
    python model_release_agent.py --mode rankings

    # monthly: benchmarks for specific models
    python model_release_agent.py --mode refresh --fields benchmarks --models "GPT-5" "Llama 4"

Table report (markdown, one table per kind of data):
    # to a file, for the models this run found or updated
    python model_release_agent.py --mode discover --months 1 --report weekly.md

    # everything in the store, to stdout, with no model calls
    python model_release_agent.py --mode rankings --report --report-scope store

    # the same as a self-contained HTML page (format inferred from .html)
    python model_release_agent.py --mode rankings --report-scope store --report models.html

A2A (trigger from an upstream agent):
    python model_release_agent.py --serve --port 8000
    The upstream agent sends a message whose text (or data part) is a JSON
    ResearchRequest, e.g. {"mode": "refresh", "fields": ["sentiment"], "stale_days": 7}.
    Plain text is treated as the query for a 'discover' run. The task's artifact
    carries a RunSummary as structured data. Add "report": true (optionally with
    "report_scope": "store" and "report_format": "html") to get a second
    artifact, "report", holding the table report as a text/markdown or
    text/html part.
"""

from __future__ import annotations

import argparse
import asyncio
import fnmatch
import functools
import json
import os
import re
import sys
import tempfile
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal, get_args

import httpx
from pydantic import BaseModel, Field, HttpUrl, ValidationError
from pydantic_ai import Agent, ModelRetry, RunContext, UsageLimits
from pydantic_ai.capabilities import WebFetch, WebSearch

DEFAULT_MODEL = os.getenv("RESEARCH_MODEL", "anthropic:claude-sonnet-5-5")
DEFAULT_STORE = Path(os.getenv("MODEL_STORE", "model_store.json"))
DEFAULT_QUERY = "notable AI model releases, open-source and proprietary, LLMs and other modalities"

# --------------------------------------------------------------------------- #
# Model selection, including OpenAI-compatible gateways
# --------------------------------------------------------------------------- #

GATEWAY_PREFIX = "gateway:"
GatewayOutput = Literal["auto", "native", "tool", "prompted"]
# Model names (after any 'vendor/' prefix) that reject a forced tool_choice, so must not use it.
_NO_FORCED_TOOL_CHOICE = ("claude", "fable", "mythos")


@dataclass(frozen=True)
class GatewayConfig:
    """An OpenAI-compatible gateway (LiteLLM, OpenRouter, vLLM, agentgateway, ...) for `gateway:<model>`."""

    base_url: str | None = None
    api_key: str | None = field(default=None, repr=False)
    name: str = "gateway"
    output: GatewayOutput = "auto"

    @classmethod
    def from_env(cls, **overrides: Any) -> GatewayConfig:
        """MODEL_GATEWAY_URL / _API_KEY / _NAME / _OUTPUT, with non-None overrides on top."""
        cfg: dict[str, Any] = {
            "base_url": os.getenv("MODEL_GATEWAY_URL"),
            "api_key": os.getenv("MODEL_GATEWAY_API_KEY"),
            "name": os.getenv("MODEL_GATEWAY_NAME", "gateway"),
            "output": os.getenv("MODEL_GATEWAY_OUTPUT", "auto"),
        }
        cfg.update({k: v for k, v in overrides.items() if v is not None})
        if cfg["output"] not in get_args(GatewayOutput):
            raise ValueError(f"Gateway output mode must be one of {get_args(GatewayOutput)}, not {cfg['output']!r}")
        return cls(**cfg)


def gateway_output_mode(model_name: str, output: GatewayOutput) -> str:
    """How structured output is requested. 'auto' uses native JSON schema output for models that
    reject a forced tool call (Claude), and Pydantic AI's default output tool for everything else."""
    if output != "auto":
        return output
    base = model_name.rsplit("/", 1)[-1].lower()
    return "native" if base.startswith(_NO_FORCED_TOOL_CHOICE) else "tool"


@functools.lru_cache(maxsize=32)
def _gateway_model(name: str, gw: GatewayConfig) -> Any:
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.profiles import ModelProfile
    from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider

    mode = gateway_output_mode(name, gw.output)
    profile = ModelProfile(default_structured_output_mode=mode)  # type: ignore[typeddict-item]
    if mode == "native":
        profile["supports_json_schema_output"] = True
    if name.rsplit("/", 1)[-1].lower().startswith(_NO_FORCED_TOOL_CHOICE):
        profile["supports_forced_tool_choice"] = False
    provider = OpenAICompatibleProvider(gw.name, base_url=gw.base_url, api_key=gw.api_key, profile=profile)
    return OpenAIChatModel(name, provider=provider)


def resolve_model(spec: Any = None, gateway: GatewayConfig | None = None) -> Any:
    """'gateway:<model id>' -> that model on the OpenAI-compatible gateway. Anything else (a Pydantic AI
    model string such as 'anthropic:claude-opus-5-5', or a Model object) is passed through unchanged."""
    spec = spec or DEFAULT_MODEL
    if not isinstance(spec, str) or not spec.startswith(GATEWAY_PREFIX):
        return spec
    name = spec[len(GATEWAY_PREFIX):].strip()
    gw = gateway or GatewayConfig.from_env()
    if not name:
        raise ValueError(f"'{spec}' names no model; use {GATEWAY_PREFIX}<model id as the gateway lists it>")
    if not gw.base_url:
        raise ValueError(f"'{spec}' needs a gateway URL: set MODEL_GATEWAY_URL or pass --gateway-url")
    return _gateway_model(name, gw)


def model_label(spec: Any) -> str:
    spec = spec or DEFAULT_MODEL
    return spec if isinstance(spec, str) else f"{type(spec).__name__}:{getattr(spec, 'model_name', '?')}"


def list_gateway_models(gw: GatewayConfig) -> list[str]:
    """Model ids the gateway serves (GET {base_url}/models), for use as gateway:<id>."""
    if not gw.base_url:
        raise ValueError("Set MODEL_GATEWAY_URL or pass --gateway-url")
    headers = {"Authorization": f"Bearer {gw.api_key}"} if gw.api_key else {}
    r = httpx.get(gw.base_url.rstrip("/") + "/models", headers=headers, timeout=20)
    r.raise_for_status()
    return sorted(m["id"] for m in r.json().get("data", []) if "id" in m)

RefreshField = Literal["sentiment", "benchmarks", "rankings"]
Category = Literal[
    "general_llm", "reasoning", "coding", "agentic", "multimodal", "small_on_device",
    "image_generation", "video_generation", "audio_speech", "embedding_retrieval",
    "science_specialised", "robotics_world_model", "other",
]
Capability = Literal[
    "coding", "agentic", "reasoning", "math", "knowledge", "multimodal", "chat", "general",
    "long_context", "retrieval", "security", "efficiency", "image", "video", "speech", "other",
]

# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #


class Benchmark(BaseModel):
    name: str = Field(description="Benchmark name and variant, e.g. 'SWE-bench Verified'")
    benchmark_id: str | None = Field(
        default=None,
        description="Canonical lowercase id: name and version only, no harness or model notes, e.g. "
        "'swe-bench-verified', 'swe-bench-pro', 'terminal-bench-2.1', 'gpqa-diamond'",
    )
    setup: str | None = Field(
        default=None,
        description="How it was run, if not the benchmark's standard setup: harness, scaffold, tools, "
        "thinking mode, sub-variant, e.g. 'poolside harness, thinking'. None when standard.",
    )
    capability: Capability | None = Field(default=None, description="What the benchmark measures")
    score: float
    unit: str = Field(default="%", description="'%', 'Elo', 'tokens/s', ...")
    higher_is_better: bool = Field(default=True, description="False for error rates, latency, cost")
    self_reported: bool = Field(
        description="True if the number comes from the model's developer rather than an independent evaluator"
    )
    source_url: HttpUrl


class LeaderboardRank(BaseModel):
    """A position on a public leaderboard, as published."""

    leaderboard: str = Field(description="e.g. 'LMArena', 'Artificial Analysis Intelligence Index'")
    track: str = Field(default="overall", description="Sub-board, e.g. 'text', 'webdev', 'text-to-image'")
    rank: int = Field(ge=1)
    out_of: int | None = Field(default=None, description="Entries on the board, if shown")
    score: float | None = Field(default=None, description="Board score (e.g. Elo), if shown")
    as_of: date | None = Field(default=None, description="Date the board showed this rank")
    capability: Capability | None = Field(default=None, description="What this board/track measures")
    source_url: HttpUrl


class Strength(BaseModel):
    """Something the model does notably well, backed by evidence."""

    feature: str = Field(description="Short tag, e.g. 'long-context retrieval', 'tool calling', 'OCR'")
    evidence: str = Field(description="One sentence: the benchmark, ranking or independent review behind it")
    source_url: HttpUrl | None = None


class Sentiment(BaseModel):
    label: Literal["very_negative", "negative", "mixed", "positive", "very_positive"]
    score: float = Field(ge=-1, le=1, description="-1 very negative ... +1 very positive")
    confidence: float = Field(ge=0, le=1, description="Lower when few or one-sided samples were found")
    sample_size: int = Field(ge=0, description="Number of distinct comments/posts/reviews actually read")
    praise: list[str] = Field(default_factory=list, description="Recurring positive themes")
    criticism: list[str] = Field(default_factory=list, description="Recurring negative themes")
    source_urls: list[HttpUrl] = Field(default_factory=list)


class ModelRelease(BaseModel):
    name: str
    developer: str
    family: str | None = Field(
        default=None, description="Product line without version, e.g. 'Claude Opus', 'GPT', 'Gemini', 'Qwen'"
    )
    version: str | None = Field(default=None, description="Version number only, e.g. '5.5', '4', '3.6'")
    variant: str | None = Field(
        default=None, description="Tier or size after the version, e.g. 'Flash', 'Pro', '27B'. None if none."
    )
    openness: Literal["open_source", "open_weights", "proprietary"] = Field(
        description="open_source = OSI-style licence (Apache-2.0, MIT); open_weights = downloadable "
        "but restricted licence; proprietary = API/product only"
    )
    licence: str | None = None
    status: Literal["released", "announced", "rumoured"]
    category: Category = Field(
        default="other", description="The single use the model is primarily positioned for. Always set it."
    )
    release_date: date | None = Field(
        default=None, description="Actual or announced date. None if unknown - never guess."
    )
    date_precision: Literal["day", "month", "quarter", "year", "unknown"] = "unknown"
    modalities: list[str] = Field(default_factory=list, description="text, vision, audio, video, ...")
    parameters: str | None = Field(default=None, description="e.g. '70B', if published")
    context_window: int | None = Field(default=None, description="Tokens, if published")
    summary: str = Field(description="2-3 sentences on what is new and who it is for")
    strengths: list[Strength] = Field(
        default_factory=list, description="Features it performs well in, each with evidence"
    )
    benchmarks: list[Benchmark] = Field(default_factory=list)
    leaderboard_ranks: list[LeaderboardRank] = Field(default_factory=list)
    sentiment: Sentiment | None = None
    source_urls: list[HttpUrl] = Field(min_length=1)


class ModelIdea(BaseModel):
    """A model that does not exist yet, proposed from gaps seen in the research."""

    title: str
    concept: str = Field(description="What the model is and how it differs from what exists")
    gap_addressed: str = Field(description="The unmet need, tied to findings in this report")
    enabling_evidence: list[str] = Field(
        description="Recent papers, releases or trends that make this plausible now"
    )
    feasibility: Literal["near_term", "medium_term", "speculative"]
    risks: list[str] = Field(default_factory=list)


class ResearchReport(BaseModel):
    """Output of a full/discover run over one time window."""

    overview: str = Field(description="Short synthesis of the landscape for this window")
    releases: list[ModelRelease]
    ideas: list[ModelIdea] = Field(default_factory=list)
    caveats: list[str] = Field(
        default_factory=list, description="Gaps, conflicting sources, unverifiable claims"
    )


class ModelUpdate(BaseModel):
    key: str = Field(description="The model's key exactly as given in the prompt")
    sentiment: Sentiment | None = Field(default=None, description="Only if sentiment was requested")
    benchmarks: list[Benchmark] | None = Field(
        default=None, description="Only if benchmarks were requested: new or changed results only"
    )
    leaderboard_ranks: list[LeaderboardRank] | None = Field(
        default=None, description="Only if rankings were requested: current positions"
    )


class RefreshResult(BaseModel):
    """Output of a refresh run: partial updates for already-known models."""

    updates: list[ModelUpdate]
    caveats: list[str] = Field(default_factory=list)


class ResearchRequest(BaseModel):
    """One job. Used by the CLI and as the A2A message payload."""

    mode: Literal["full", "discover", "refresh", "rankings"] = "discover"
    model: str | None = Field(
        default=None,
        description="Model for this job: a Pydantic AI model string such as 'anthropic:claude-opus-5-5', or "
        "'gateway:<model id>' for the configured OpenAI-compatible gateway. Defaults to the server's model.",
    )
    query: str = Field(default=DEFAULT_QUERY, description="Scope of the research (full/discover)")
    months: int = Field(default=1, ge=1, le=60, description="Look back this many months from today")
    chunk_months: int = Field(
        default=3, ge=1, le=12, description="full/discover: research the window in chunks this long"
    )
    fields: list[RefreshField] = Field(default=["sentiment"], description="refresh: which fields to update")
    models: list[str] | None = Field(default=None, description="refresh: limit to these model names")
    stale_days: int = Field(default=0, ge=0, description="refresh: skip models updated more recently than this")
    batch_size: int = Field(default=5, ge=1, le=20, description="refresh: models per agent run")
    include_ideas: bool = Field(default=True, description="full/discover: propose new model ideas")
    changes_days: int = Field(
        default=30, ge=0, le=3650, description="report: list changes recorded in the last N days"
    )
    report: bool = Field(
        default=False, description="Also return a report that lays the data out in tables"
    )
    report_format: Literal["markdown", "html"] = Field(
        default="markdown", description="report: markdown, or a self-contained HTML page"
    )
    report_scope: Literal["run", "store"] = Field(
        default="run",
        description="report: 'run' = models touched by this run; 'store' = every tracked model "
        "(with mode 'rankings' this makes no model calls)",
    )


class Usage(BaseModel):
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class RankEntry(BaseModel):
    """A model's position among tracked models for one capability, from independent evidence only."""

    name: str
    developer: str
    family: str | None = None
    version: str | None = None
    rank: int | None = Field(description="Set only when status is 'ranked'")
    status: Literal["ranked", "unverified", "insufficient"] = Field(
        description="ranked = enough independent evidence; unverified = only developer-reported "
        "comparisons; insufficient = too little evidence either way"
    )
    confidence: Literal["high", "medium", "low"] | None = None
    win_rate: float | None = Field(
        default=None, description="0-100: share of independent head-to-head comparisons won"
    )
    matchups: float = Field(default=0, description="Independent comparisons (leaderboard ones count double)")
    evidence: list[str] = Field(default_factory=list, description="The independent results behind the rank")
    claimed_wins: int = 0
    claimed_matchups: int = Field(default=0, description="Comparisons that rest on developer-reported scores")
    sentiment: str | None = None
    flags: list[str] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)


class ChangeEntry(BaseModel):
    """One recorded change to a tracked model."""

    on: date
    model: str
    kind: Literal["new result", "revised result", "new listing", "rank moved", "sentiment"]
    item: str
    before: str | None = None
    after: str
    direction: Literal["better", "worse", "same"] | None = None


class RunSummary(BaseModel):
    request: ResearchRequest
    model: str = Field(default="", description="Model the job ran with")
    ran_on: date
    window_start: date
    new_models: list[str] = Field(default_factory=list)
    updated_models: list[str] = Field(default_factory=list)
    releases: list[ModelRelease] = Field(default_factory=list, description="Records touched by this run")
    rankings: dict[str, list[RankEntry]] = Field(
        default_factory=dict, description="Per capability (coding, agentic, ...), across the whole store"
    )
    ideas: list[ModelIdea] = Field(default_factory=list)
    overview: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    changes: list[ChangeEntry] = Field(
        default_factory=list, description="Recorded changes to in-scope models in the last changes_days days"
    )
    report_content: str | None = Field(
        default=None, description="Table report in request.report_format, if request.report was set"
    )


# --------------------------------------------------------------------------- #
# Store: what we already know, so later runs can skip or partially update it
# --------------------------------------------------------------------------- #


class SentimentPoint(BaseModel):
    on: date
    score: float
    label: str
    sample_size: int
    seeded: bool = False


class BenchmarkPoint(BaseModel):
    on: date
    benchmark_id: str
    name: str
    setup: str | None = None
    score: float
    unit: str = "%"
    higher_is_better: bool = True
    self_reported: bool
    source_url: HttpUrl | None = None
    seeded: bool = Field(default=False, description="Backfilled from data that predates history tracking")


class RankPoint(BaseModel):
    on: date
    leaderboard: str
    track: str
    rank: int
    out_of: int | None = None
    score: float | None = None
    seeded: bool = False


class StoredModel(BaseModel):
    release: ModelRelease
    first_seen: date
    updated: dict[str, date] = Field(default_factory=dict, description="field name -> last update")
    sentiment_history: list[SentimentPoint] = Field(default_factory=list)
    benchmark_history: list[BenchmarkPoint] = Field(default_factory=list)
    rank_history: list[RankPoint] = Field(default_factory=list)


def model_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


# --------------------------------------------------------------------------- #
# Normalisation: canonical benchmark ids, capabilities and model identity.
# Used to backfill old store records and to tidy what the agents return.
# --------------------------------------------------------------------------- #

_NEUTRAL_SETUPS = {"", "public", "standard", "default", "official", "full"}

_CAPABILITY_RULES: list[tuple[Capability, str]] = [  # first match wins; text is hyphen-separated
    ("security", r"cyber|exploit|\bcwe|security|\bctf"),
    ("efficiency", r"speed|latency|throughput|cost|tokens-per"),
    ("coding", r"swe|terminal-bench|livecodebench|humaneval|mbpp|aider|codeforces|frontiercode|scicode|"
               r"bigcodebench|webdev|vibe|code|programming|cursorbench"),
    ("agentic", r"\btau|osworld|browsecomp|gaia|webarena|\bmcp|toolathlon|vending|agent|computer-use|gdpval|"
                r"automationbench|pinchbench|hermes"),
    ("math", r"aime|hmmt|frontiermath|\bmath|\bimo\b|olympiad"),
    ("reasoning", r"arc-agi|humanitys-last-exam|\bhle\b|gpqa|reasoning|simplebench"),
    ("long_context", r"\blcr\b|ruler|long-context|needle|mrcr|loft"),
    ("retrieval", r"mteb|beir|retrieval|rerank|embedding"),
    ("knowledge", r"mmlu|simpleqa|knowledge|trivia|healthbench"),
    ("multimodal", r"mmmu|vqa|chart|ocr|video-mme|vision|omni"),
    ("image", r"text-to-image|image-edit|image|genai-bench|geneval"),
    ("video", r"text-to-video|video"),
    ("speech", r"tts|\basr\b|speech|voice|\bwer\b|transcri|audio"),
    ("chat", r"\btext\b|chat|creative|style"),
    ("general", r"intelligence-index|vals-index|arena|overall|\belo\b"),
]


def _norm_version_tokens(text: str) -> str:
    text = re.sub(r"\bv(?=\d)", "", text)  # v2.0 -> 2.0
    return re.sub(r"(\d+(?:\.\d+)*?)(?:\.0)+\b", r"\1", text)  # 2.0 -> 2, 4.10 stays


def canonical_benchmark(name: str) -> tuple[str, str | None]:
    """'Terminal-Bench 2.1 (poolside harness, thinking)' -> ('terminal-bench-2.1', 'poolside harness, thinking')."""
    setups = [m.strip() for m in re.findall(r"\(([^)]*)\)", name)]
    base = re.sub(r"\([^)]*\)", " ", name).lower().replace("'", "").replace("’", "")
    base = _norm_version_tokens(base)
    base = re.sub(r"terminal\s*-?\s*bench", "terminal-bench", base)
    base = re.sub(r"\bswe\s*-?\s*bench", "swe-bench", base)
    base = re.sub(r"\bswe\s*-?\s*pro\b", "swe-bench pro", base)
    bid = re.sub(r"[^a-z0-9.]+", "-", base).strip("-.")
    setup = ", ".join(x for x in setups if x.lower() not in _NEUTRAL_SETUPS) or None
    return bid, setup


def setup_key(setup: str | None) -> str:
    s = " ".join((setup or "").lower().split())
    return "" if s in _NEUTRAL_SETUPS else s


def capability_of(text: str) -> Capability:
    t = re.sub(r"[^a-z0-9.]+", "-", text.lower().replace("'", "").replace("’", ""))
    for cap, pattern in _CAPABILITY_RULES:
        if re.search(pattern, t):
            return cap
    return "other"


_VERSION_RE = re.compile(
    r"^(?P<fam>.*?)[\s\-.]*(?P<ver>(?:(?<=[\s\-])[A-Za-z](?=\d))?\d+(?:\.\d+)*)(?![\d.]*[A-Za-z])(?P<rest>.*)$"
)
_TIER_WORDS = {"large", "medium", "small", "mini", "nano", "pro", "flash", "lite", "max", "ultra", "plus", "base"}


def parse_identity(name: str, developer: str = "") -> tuple[str, str | None, str | None]:
    """'Claude Opus 5.5' -> ('Claude Opus', '5.5', None); 'Qwen3.6-27B (and ...)' -> ('Qwen', '3.6', '27B')."""
    clean = " ".join(re.sub(r"\([^)]*\)", " ", name).split())
    m = _VERSION_RE.match(clean)
    if not m or not m["fam"].strip(" -."):
        return clean, None, None
    family = m["fam"].strip(" -.")
    # 'NVIDIA Nemotron' -> 'Nemotron', but keep 'Mistral Large' and 'MiniMax' as they are.
    dev = developer.split()[0] if developer.split() else ""
    rest = family[len(dev):].strip() if dev and family.lower().startswith(dev.lower() + " ") else ""
    if rest and len(rest) >= 4 and rest.split()[0].lower() not in _TIER_WORDS:
        family = rest
    version = re.sub(r"(?:\.0)+$", "", m["ver"])
    variant = m["rest"].strip(" -/") or None
    return family, version, variant


def version_key(version: str | None) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", version or "")) or (-1,)


def family_key(r: ModelRelease) -> str:
    return re.sub(r"[^a-z0-9]+", "", (r.family or r.name).lower())


def normalise_benchmarks(bs: list[Benchmark]) -> None:
    for b in bs:
        bid, setup = canonical_benchmark(b.name)
        b.benchmark_id = b.benchmark_id or bid
        if b.setup is None:
            b.setup = setup
        if b.capability in (None, "other"):
            b.capability = capability_of(f"{b.benchmark_id} {b.name}")


def normalise_ranks(rs: list[LeaderboardRank]) -> None:
    for lr in rs:
        if lr.capability in (None, "other"):
            lr.capability = capability_of(f"{lr.leaderboard} {lr.track}")


def normalise_release(r: ModelRelease) -> ModelRelease:
    """Fill identity, canonical benchmark ids and capabilities where the source left them empty."""
    if r.family is None:
        r.family, r.version, r.variant = parse_identity(r.name, r.developer)
    normalise_benchmarks(r.benchmarks)
    normalise_ranks(r.leaderboard_ranks)
    return r


def _bkey(b: Benchmark | BenchmarkPoint) -> tuple[str, str, bool]:
    return (b.benchmark_id or canonical_benchmark(b.name)[0], setup_key(b.setup), b.self_reported)


def _rkey(r: LeaderboardRank | RankPoint) -> tuple[str, str]:
    return (r.leaderboard.lower().strip(), r.track.lower().strip())


def _fmt_score(score: float, unit: str) -> str:
    return f"{score:g}{unit if unit in ('', '%') else ' ' + unit}"


def _better(new: float, old: float, higher_is_better: bool) -> Literal["better", "worse", "same"]:
    if new == old:
        return "same"
    return "better" if (new > old) == higher_is_better else "worse"


def sentiment_text(s: Sentiment | None) -> str | None:
    if not s:
        return None
    weak = " - few samples" if s.sample_size < 5 or s.confidence < 0.4 else ""
    return f"{_pretty(s.label)} {s.score:+.2f} (n={s.sample_size}{weak})"


def _pretty(v: str) -> str:
    return v.replace("_", " ")


STORE_SCHEMA = 2


class Store(BaseModel):
    schema_version: int = 1
    models: dict[str, StoredModel] = Field(default_factory=dict)
    ideas: list[ModelIdea] = Field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> Store:
        store = cls.model_validate_json(path.read_text()) if path.exists() else cls()
        store.migrate()
        return store

    def save(self, path: Path) -> None:
        # Write-then-rename so a crash mid-write can't corrupt the store.
        fd, tmp = tempfile.mkstemp(dir=path.parent or ".", suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            f.write(self.model_dump_json(indent=2))
        os.replace(tmp, path)

    def migrate(self) -> None:
        """Bring records from older versions of this script up to date. Idempotent; no model calls."""
        upgrading = self.schema_version < 2
        for sm in self.models.values():
            normalise_release(sm.release)
            if upgrading:
                for p in sm.sentiment_history:
                    p.seeded = True  # recorded before change tracking: a baseline, not a change
            if not sm.benchmark_history and sm.release.benchmarks:
                self._record_benchmarks(sm, sm.release.benchmarks, sm.updated.get("benchmarks", sm.first_seen), True)
            if not sm.rank_history and sm.release.leaderboard_ranks:
                self._record_ranks(sm, sm.release.leaderboard_ranks, sm.updated.get("rankings", sm.first_seen), True)
        self.schema_version = STORE_SCHEMA

    # -- history ------------------------------------------------------------ #

    def _record_sentiment(self, sm: StoredModel, s: Sentiment, today: date) -> None:
        sm.sentiment_history.append(
            SentimentPoint(on=today, score=s.score, label=s.label, sample_size=s.sample_size)
        )
        sm.updated["sentiment"] = today

    def _record_benchmarks(self, sm: StoredModel, bs: list[Benchmark], on: date, seeded: bool = False) -> None:
        """Append a point for each result that is new or whose score changed."""
        last = {_bkey(p): p for p in sm.benchmark_history}
        for b in bs:
            prev = last.get(_bkey(b))
            if prev is None or prev.score != b.score:
                sm.benchmark_history.append(BenchmarkPoint(
                    on=on, benchmark_id=_bkey(b)[0], name=b.name, setup=b.setup, score=b.score, unit=b.unit,
                    higher_is_better=b.higher_is_better, self_reported=b.self_reported,
                    source_url=b.source_url, seeded=seeded,
                ))

    def _record_ranks(self, sm: StoredModel, rs: list[LeaderboardRank], on: date, seeded: bool = False) -> None:
        last = {_rkey(p): p for p in sm.rank_history}
        for r in rs:
            prev = last.get(_rkey(r))
            if prev is None or (prev.rank, prev.score) != (r.rank, r.score):
                sm.rank_history.append(RankPoint(
                    on=r.as_of or on, leaderboard=r.leaderboard, track=r.track, rank=r.rank,
                    out_of=r.out_of, score=r.score, seeded=seeded,
                ))

    @staticmethod
    def _merge_benchmarks(old: list[Benchmark], new: list[Benchmark]) -> list[Benchmark]:
        merged = {_bkey(b): b for b in old}
        merged.update({_bkey(b): b for b in new})
        return list(merged.values())

    @staticmethod
    def _merge_ranks(old: list[LeaderboardRank], new: list[LeaderboardRank]) -> list[LeaderboardRank]:
        # A leaderboard position is a snapshot: the new one replaces the old for that board.
        merged = {_rkey(r): r for r in old}
        merged.update({_rkey(r): r for r in new})
        return list(merged.values())

    # -- writes ------------------------------------------------------------- #

    def upsert(self, release: ModelRelease, today: date) -> bool:
        """Insert or replace a full record. Returns True if the model is new."""
        normalise_release(release)
        key = model_key(release.name)
        existing = self.models.get(key)
        sm = existing or StoredModel(release=release, first_seen=today)
        if existing:
            # Don't let a thinner re-research wipe data we already hold.
            old = existing.release
            if release.sentiment is None:
                release.sentiment = old.sentiment
            release.benchmarks = self._merge_benchmarks(old.benchmarks, release.benchmarks)
            release.leaderboard_ranks = self._merge_ranks(old.leaderboard_ranks, release.leaderboard_ranks)
            if not release.strengths:
                release.strengths = old.strengths
            if release.category == "other":
                release.category = old.category
            sm.release = release
        sm.updated["full"] = today
        if release.benchmarks:
            self._record_benchmarks(sm, release.benchmarks, today)
            sm.updated["benchmarks"] = today
        if release.leaderboard_ranks:
            self._record_ranks(sm, release.leaderboard_ranks, today)
            sm.updated["rankings"] = today
        if release.sentiment and (existing is None or release.sentiment is not existing.release.sentiment):
            self._record_sentiment(sm, release.sentiment, today)
        self.models[key] = sm
        return existing is None

    def apply(self, update: ModelUpdate, today: date) -> None:
        sm = self.models[update.key]
        if update.sentiment is not None:
            sm.release.sentiment = update.sentiment
            self._record_sentiment(sm, update.sentiment, today)
        if update.benchmarks is not None:
            normalise_benchmarks(update.benchmarks)
            sm.release.benchmarks = self._merge_benchmarks(sm.release.benchmarks, update.benchmarks)
            self._record_benchmarks(sm, update.benchmarks, today)
            sm.updated["benchmarks"] = today
        if update.leaderboard_ranks is not None:
            normalise_ranks(update.leaderboard_ranks)
            sm.release.leaderboard_ranks = self._merge_ranks(sm.release.leaderboard_ranks, update.leaderboard_ranks)
            self._record_ranks(sm, update.leaderboard_ranks, today)
            sm.updated["rankings"] = today

    # -- derived views (computed locally; no tokens) ------------------------ #

    def successors(self) -> dict[str, str]:
        """key -> name of a newer released version in the same family and variant."""
        lines: dict[tuple[str, str], list[tuple[str, ModelRelease]]] = {}
        for k, sm in self.models.items():
            r = sm.release
            if r.version:
                prefix = re.match(r"[A-Za-z]*", r.version)[0].lower()
                lines.setdefault((family_key(r), prefix, (r.variant or "").lower()), []).append((k, r))
        out: dict[str, str] = {}
        for members in lines.values():
            released = [(k, r) for k, r in members if r.status == "released"]
            for k, r in members:
                newer = [x for _, x in released if version_key(x.version) > version_key(r.version)]
                if newer:
                    out[k] = max(newer, key=lambda x: version_key(x.version)).name
        return out

    def rankings(self) -> dict[str, list[RankEntry]]:
        """Rank tracked models per capability from independent head-to-head comparisons.

        Results are only compared when they are the same benchmark run the same way
        (canonical id and setup). Each pair of models on a shared benchmark or
        leaderboard is a matchup; a model's win rate is the share it won. Only
        independent results count toward the rank (leaderboard matchups count
        double). Developer-reported comparisons are shown as unverified claims.
        A model needs at least 4 independent matchups to be ranked.
        """
        succ = self.successors()
        groups: dict[Capability, dict[tuple, list[tuple[str, float, bool, bool, str]]]] = {}
        for k, sm in self.models.items():
            for b in sm.release.benchmarks:
                cap = b.capability or "other"
                g = ("bench", _bkey(b)[0], setup_key(b.setup), b.unit)
                label = f"{b.name} {_fmt_score(b.score, b.unit)}"
                groups.setdefault(cap, {}).setdefault(g, []).append(
                    (k, b.score, b.higher_is_better, not b.self_reported, label))
            for lr in sm.release.leaderboard_ranks:
                cap = lr.capability or "other"
                g = ("board", *_rkey(lr))
                label = f"{lr.leaderboard} {lr.track} #{lr.rank}" + (f"/{lr.out_of}" if lr.out_of else "")
                groups.setdefault(cap, {}).setdefault(g, []).append((k, float(lr.rank), False, True, label))

        out: dict[str, list[RankEntry]] = {}
        for cap in sorted(groups):
            tally: dict[str, dict[str, Any]] = {}

            def t(k: str) -> dict[str, Any]:
                return tally.setdefault(k, {"w": 0.0, "n": 0.0, "groups": set(), "ev": [], "cw": 0, "cn": 0})

            for g, rows in groups[cap].items():
                weight = 2.0 if g[0] == "board" else 1.0
                # one result per model per group: prefer independent
                best: dict[str, tuple] = {}
                for row in rows:
                    if row[0] not in best or (row[3] and not best[row[0]][3]):
                        best[row[0]] = row
                rows = list(best.values())
                for k, *_ in rows:
                    t(k)
                for i, a in enumerate(rows):
                    for b in rows[i + 1:]:
                        hib = a[2]
                        res = 0.5 if a[1] == b[1] else 1.0 if (a[1] > b[1]) == hib else 0.0
                        if a[3] and b[3]:
                            for k, won in ((a[0], res), (b[0], 1 - res)):
                                t(k)["w"] += weight * won
                                t(k)["n"] += weight
                                t(k)["groups"].add(g)
                        else:
                            for k, won in ((a[0], res), (b[0], 1 - res)):
                                t(k)["cw"] += won
                                t(k)["cn"] += 1
                for k, _, _, indep, label in rows:
                    if indep and t(k)["groups"] and g in t(k)["groups"]:
                        t(k)["ev"].append(label)

            entries: list[RankEntry] = []
            for k, x in tally.items():
                r = self.models[k].release
                ranked = x["n"] >= 4
                status = "ranked" if ranked else "unverified" if x["cn"] else "insufficient"
                conf = None
                if ranked:
                    ng = len(x["groups"])
                    conf = "high" if ng >= 3 and x["n"] >= 10 else "medium" if ng >= 2 or x["n"] >= 8 else "low"
                win = round(100 * x["w"] / x["n"], 1) if x["n"] else None
                claim = x["cw"] / x["cn"] if x["cn"] else None
                flags = []
                strong = (win is not None and win >= 60) or (claim is not None and claim >= 0.6)
                if strong and r.sentiment and r.sentiment.score <= 0:
                    flags.append(f"benchmarks look strong but reviews are {_pretty(r.sentiment.label)}")
                if k in succ:
                    flags.append(f"superseded by {succ[k]}")
                if not ranked and x["cn"] and not x["n"]:
                    flags.append("only developer-reported comparisons")
                entries.append(RankEntry(
                    name=r.name, developer=r.developer, family=r.family, version=r.version, rank=None,
                    status=status, confidence=conf, win_rate=win, matchups=x["n"],
                    evidence=sorted(set(x["ev"]))[:6], claimed_wins=round(x["cw"]), claimed_matchups=x["cn"],
                    sentiment=sentiment_text(r.sentiment), flags=flags,
                    strengths=[s.feature for s in r.strengths],
                ))
            ranked_e = sorted((e for e in entries if e.status == "ranked"),
                              key=lambda e: (-(e.win_rate or 0), -e.matchups, e.name))
            prev: RankEntry | None = None
            for i, e in enumerate(ranked_e):
                e.rank = prev.rank if prev and prev.win_rate == e.win_rate else i + 1
                prev = e
            # Unranked models are listed alphabetically so their order implies nothing.
            rest = sorted((e for e in entries if e.status != "ranked"), key=lambda e: (e.status, e.name.lower()))
            if ranked_e or rest:
                out[cap] = ranked_e + rest
        return out

    def changes(self, since: date) -> list[ChangeEntry]:
        """Recorded changes on or after `since`, newest first. Backfilled points are not changes."""
        out: list[ChangeEntry] = []
        for sm in self.models.values():
            name = sm.release.name
            prev_b: dict[tuple, BenchmarkPoint] = {}
            for p in sorted(sm.benchmark_history, key=lambda p: p.on):
                before = prev_b.get(_bkey(p))
                prev_b[_bkey(p)] = p
                if p.seeded or p.on < since:
                    continue
                item = p.name + ("" if p.self_reported else " (independent)")
                out.append(ChangeEntry(
                    on=p.on, model=name, kind="revised result" if before else "new result", item=item,
                    before=_fmt_score(before.score, before.unit) if before else None,
                    after=_fmt_score(p.score, p.unit),
                    direction=_better(p.score, before.score, p.higher_is_better) if before else None,
                ))
            prev_r: dict[tuple, RankPoint] = {}
            for p in sorted(sm.rank_history, key=lambda p: p.on):
                before_r = prev_r.get(_rkey(p))
                prev_r[_rkey(p)] = p
                if p.seeded or p.on < since:
                    continue
                fmt = lambda q: f"#{q.rank}" + (f"/{q.out_of}" if q.out_of else "")  # noqa: E731
                out.append(ChangeEntry(
                    on=p.on, model=name, kind="rank moved" if before_r else "new listing",
                    item=f"{p.leaderboard} ({p.track})", before=fmt(before_r) if before_r else None,
                    after=fmt(p), direction=_better(p.rank, before_r.rank, False) if before_r else None,
                ))
            hist = sorted(sm.sentiment_history, key=lambda p: p.on)
            for i, p in enumerate(hist):
                if p.seeded or p.on < since:
                    continue
                before_s = hist[i - 1] if i else None
                if before_s and before_s.label == p.label and abs(before_s.score - p.score) < 0.1:
                    continue
                out.append(ChangeEntry(
                    on=p.on, model=name, kind="sentiment", item=f"community sentiment (n={p.sample_size})",
                    before=f"{_pretty(before_s.label)} {before_s.score:+.2f}" if before_s else None,
                    after=f"{_pretty(p.label)} {p.score:+.2f}",
                    direction=_better(p.score, before_s.score, True) if before_s else None,
                ))
        return sorted(out, key=lambda c: (c.on, c.model), reverse=True)

    def families(self) -> dict[str, list[StoredModel]]:
        """Product lines with two or more tracked versions, oldest version first."""
        fams: dict[str, list[StoredModel]] = {}
        for sm in self.models.values():
            fams.setdefault(family_key(sm.release), []).append(sm)
        return {
            members[0].release.family or members[0].release.name: sorted(
                members, key=lambda m: (version_key(m.release.version), m.release.release_date or date.min,
                                        (m.release.variant or "").lower()))
            for members in sorted(fams.values(), key=lambda ms: (ms[0].release.family or "").lower())
            if len(members) >= 2 and any(m.release.version for m in members)
        }

    def stale(self, fields: list[str], stale_days: int, names: list[str] | None, today: date) -> list[str]:
        """Keys due a refresh, least recently updated first."""
        wanted = {model_key(n) for n in names} if names else None
        cutoff = today - timedelta(days=stale_days)

        def last(key: str) -> date:
            return min(self.models[key].updated.get(f, date.min) for f in fields)

        keys = [
            k for k in self.models
            if (wanted is None or k in wanted) and (stale_days == 0 or last(k) <= cutoff)
        ]
        return sorted(keys, key=last)


# --------------------------------------------------------------------------- #
# Dependencies and tools (shared by both agents)
# --------------------------------------------------------------------------- #


@dataclass
class Deps:
    http: httpx.AsyncClient
    today: date
    window_start: date
    window_end: date
    known: dict[str, str] = field(default_factory=dict)  # key -> display name
    skip_known: bool = False
    batch_keys: set[str] = field(default_factory=set)
    fields: list[str] = field(default_factory=list)
    include_ideas: bool = True
    hf_token: str | None = None
    reddit_client_id: str | None = None
    reddit_client_secret: str | None = None
    reddit_token: str | None = None
    reddit_token_expiry: float = 0.0


async def _get_json(ctx: RunContext[Deps], url: str, **kwargs: Any) -> Any:
    try:
        r = await ctx.deps.http.get(url, **kwargs)
        r.raise_for_status()
        return r.json()
    except httpx.HTTPStatusError as e:
        raise ModelRetry(f"{url} returned HTTP {e.response.status_code}; check the arguments.") from e
    except httpx.HTTPError as e:
        raise ModelRetry(f"Request to {url} failed ({type(e).__name__}); try again or use web search.") from e


# --- Hugging Face ---------------------------------------------------------- #


def _hf_headers(deps: Deps) -> dict[str, str]:
    return {"Authorization": f"Bearer {deps.hf_token}"} if deps.hf_token else {}


def _hf_summary(m: dict[str, Any]) -> dict[str, Any]:
    tags = m.get("tags") or []
    card = m.get("cardData") or {}
    licence = card.get("license") or next((t[8:] for t in tags if t.startswith("license:")), None)
    return {
        "id": m.get("id"),
        "url": f"https://huggingface.co/{m.get('id')}",
        "created_at": m.get("createdAt"),
        "licence": licence,
        "pipeline_tag": m.get("pipeline_tag"),
        "downloads_30d": m.get("downloads"),
        "likes": m.get("likes"),
    }


async def huggingface_search(
    ctx: RunContext[Deps],
    query: str | None = None,
    sort: Literal["trendingScore", "createdAt", "downloads", "likes"] = "likes",
    task: str | None = None,
    limit: int = 15,
) -> list[dict[str, Any]]:
    """Search open models on the Hugging Face Hub, created inside the research window.

    Args:
        query: Name fragment or organisation, e.g. 'llama' or 'mistralai'. Omit to browse.
        sort: 'likes'/'downloads' for the most adopted, 'createdAt' for newest, 'trendingScore' for hot now.
        task: Optional pipeline filter, e.g. 'text-generation', 'text-to-image'.
        limit: Results to return (max 30).
    """
    # The Hub has no created-date filter, so over-fetch and filter here.
    params: dict[str, Any] = {"sort": sort, "direction": -1, "limit": 100, "full": "true"}
    if query:
        params["search"] = query
    if task:
        params["pipeline_tag"] = task
    data = await _get_json(ctx, "https://huggingface.co/api/models", params=params, headers=_hf_headers(ctx.deps))
    lo, hi = ctx.deps.window_start.isoformat(), (ctx.deps.window_end + timedelta(days=1)).isoformat()
    hits = [_hf_summary(m) for m in data if lo <= (m.get("createdAt") or "")[:10] < hi]
    return hits[: min(limit, 30)]


async def huggingface_model(ctx: RunContext[Deps], repo_id: str) -> dict[str, Any]:
    """Get release date, licence and adoption stats for one Hub model.

    Args:
        repo_id: Full repo id, e.g. 'meta-llama/Llama-3.3-70B-Instruct'.
    """
    if not re.fullmatch(r"[\w.\-]+/[\w.\-]+", repo_id):
        raise ModelRetry("repo_id must look like 'org/model-name'. Use huggingface_search to find it.")
    data = await _get_json(ctx, f"https://huggingface.co/api/models/{repo_id}", headers=_hf_headers(ctx.deps))
    out = _hf_summary(data)
    out["base_model"] = (data.get("cardData") or {}).get("base_model")
    out["safetensors_params"] = (data.get("safetensors") or {}).get("total")
    return out


# --- Reddit (sentiment raw material) ----------------------------------------- #

REDDIT_UA = os.getenv("REDDIT_USER_AGENT", "python:model-release-agent:2.0 (research)")
DEFAULT_SUBREDDITS = ["LocalLLaMA", "MachineLearning", "singularity", "OpenAI", "ClaudeAI"]


def _reddit_range(deps: Deps) -> str:
    """Smallest Reddit time filter that covers the window."""
    days = (deps.today - deps.window_start).days
    return "week" if days <= 7 else "month" if days <= 31 else "year" if days <= 366 else "all"


async def _reddit_token(deps: Deps) -> str:
    """App-only OAuth token, cached on deps until shortly before expiry."""
    if not (deps.reddit_client_id and deps.reddit_client_secret):
        raise ModelRetry(
            "Reddit credentials are not configured. Do not call this tool again; "
            "use web search for community discussion instead and note the gap in caveats."
        )
    now = datetime.now(timezone.utc).timestamp()
    if deps.reddit_token and now < deps.reddit_token_expiry:
        return deps.reddit_token
    r = await deps.http.post(
        "https://www.reddit.com/api/v1/access_token",
        auth=(deps.reddit_client_id, deps.reddit_client_secret),
        data={"grant_type": "client_credentials"},
        headers={"User-Agent": REDDIT_UA},
    )
    if r.status_code != 200 or "access_token" not in r.json():
        raise ModelRetry(f"Reddit auth failed (HTTP {r.status_code}). Do not retry; use web search instead.")
    body = r.json()
    deps.reddit_token = body["access_token"]
    deps.reddit_token_expiry = now + body.get("expires_in", 3600) - 60
    return deps.reddit_token


async def _reddit_get(deps: Deps, path: str, params: dict[str, Any]) -> Any:
    token = await _reddit_token(deps)
    r = await deps.http.get(
        f"https://oauth.reddit.com{path}",
        params={**params, "raw_json": 1},
        headers={"Authorization": f"Bearer {token}", "User-Agent": REDDIT_UA},
    )
    if r.status_code == 429:
        wait = r.headers.get("retry-after", "60")
        raise ModelRetry(f"Reddit rate limit hit; retry after {wait}s or continue with web search.")
    if r.status_code >= 400:
        raise ModelRetry(f"Reddit returned HTTP {r.status_code} for {path}; check the arguments.")
    return r.json()


async def reddit_discussion(
    ctx: RunContext[Deps],
    query: str,
    subreddits: list[str] | None = None,
    max_posts: int = 5,
    comments_per_post: int = 8,
) -> list[dict[str, Any]]:
    """Fetch Reddit posts and their top comments about a model, for sentiment analysis.

    Only posts inside the research window are returned. You judge the sentiment:
    weigh comments by score, and note that each subreddit has its own slant
    (r/LocalLLaMA favours open weights, vendor subreddits favour their vendor).

    Args:
        query: Model name as people write it, e.g. 'Llama 4' or 'GPT-5'.
        subreddits: Subreddits to search, without 'r/'. Defaults to the main AI ones.
        max_posts: Posts to return (max 10).
        comments_per_post: Top comments per post (max 20).
    """
    deps = ctx.deps
    subs = [s for s in (subreddits or DEFAULT_SUBREDDITS) if re.fullmatch(r"\w{2,21}", s)]
    if not subs:
        raise ModelRetry("subreddits must be plain names like 'LocalLLaMA'.")
    listing = await _reddit_get(
        deps,
        f"/r/{'+'.join(subs)}/search",
        {"q": query, "restrict_sr": 1, "sort": "relevance", "t": _reddit_range(deps), "type": "link", "limit": 25},
    )
    lo = datetime.combine(deps.window_start, datetime.min.time(), timezone.utc).timestamp()
    hi = datetime.combine(deps.window_end + timedelta(days=1), datetime.min.time(), timezone.utc).timestamp()
    posts = [c["data"] for c in listing["data"]["children"]]
    posts = [p for p in posts if lo <= p.get("created_utc", 0) < hi][: min(max_posts, 10)]

    async def with_comments(post: dict[str, Any]) -> dict[str, Any]:
        thread = await _reddit_get(
            deps, f"/comments/{post['id']}", {"sort": "top", "depth": 1, "limit": min(comments_per_post, 20)}
        )
        comments = [
            {"text": c["data"].get("body", "")[:500], "score": c["data"].get("score")}
            for c in thread[1]["data"]["children"]
            if c.get("kind") == "t1" and c["data"].get("body") not in (None, "[deleted]", "[removed]")
        ]
        return {
            "title": post.get("title"),
            "subreddit": post.get("subreddit"),
            "date": datetime.fromtimestamp(post.get("created_utc", 0), timezone.utc).date().isoformat(),
            "score": post.get("score"),
            "upvote_ratio": post.get("upvote_ratio"),
            "text": (post.get("selftext") or "")[:500],
            "url": f"https://www.reddit.com{post.get('permalink')}",
            "top_comments": comments,
        }

    return list(await asyncio.gather(*(with_comments(p) for p in posts)))


# --------------------------------------------------------------------------- #
# Agent 1: research (full / discover)
# --------------------------------------------------------------------------- #

GROUND_RULES = """\
Your training data is out of date for this field, so every factual claim must
come from a tool call made in this run. Never invent a date, score or URL;
unknown stays null. If sources conflict, prefer the primary source and note
the conflict in caveats.

Benchmarks: record only numbers you saw on a page, with its URL. Mark
developer-published numbers as self_reported. Rankings are built only from
independent results, so actively look for them - third-party leaderboards and
evaluators such as Artificial Analysis, the official SWE-bench and
Terminal-Bench leaderboards, LMArena, Epoch AI, Vals.ai, Aider and
LiveCodeBench - and record each as its own entry with self_reported false.
For every result set benchmark_id (canonical name and version only, e.g.
'swe-bench-verified', 'terminal-bench-2.1'), setup (any non-standard harness,
scaffold, tool use or thinking mode, e.g. 'poolside harness, thinking'; null if
standard) and capability. Results are only compared when id and setup match.

Identity: set family (product line without version, e.g. 'Claude Opus',
'GPT', 'Gemini'), version (e.g. '5.5') and variant (tier or size such as
'Flash' or '27B', else null), consistently across releases of the same line,
so versions can be tracked over time.

Leaderboard ranks: record a position only as shown on the leaderboard's own
page or a page quoting it, with the board, track, date seen and URL.
Leaderboards move, so always set as_of.

Sentiment: call reddit_discussion and search for reviews and community
discussion. Read at least a handful of samples per model, weigh praise and
criticism (highly upvoted comments count for more), and set confidence low
when samples are few or one-sided. sample_size is the count of posts and
comments you actually read.
"""

research_agent = Agent(
    DEFAULT_MODEL,
    deps_type=Deps,
    output_type=ResearchReport,
    instructions="You are a research analyst tracking AI model releases across open-source and "
    "proprietary developers.\n\n" + GROUND_RULES + """
Method:
1. Search the web for releases matching the query inside the time window.
   Cover both open and proprietary models unless the query restricts it.
   Prefer primary sources: developer blogs, model cards, papers, changelogs.
2. For open models, use the Hugging Face tools for creation date, licence and
   adoption figures.
3. Models that were announced or credibly rumoured inside the window are
   welcome, with status set accordingly.
4. Category: pick the one category the model is primarily positioned for.
   A general chat model that also codes well is general_llm, with coding as
   a strength. (Rankings are per capability, from benchmark results, so a
   general model's coding results still count toward the coding ranking.)
5. Strengths: list the features it performs well in. Each needs evidence from
   this run - a benchmark result, a leaderboard position or an independent
   review. Marketing claims alone do not count; prefer independent evidence.
6. Leaderboard ranks: check the public leaderboards relevant to the category
   (e.g. LMArena, Artificial Analysis, Hugging Face leaderboards).
""",
    tools=[huggingface_search, huggingface_model, reddit_discussion],
    capabilities=[WebSearch(local="duckduckgo"), WebFetch(local=True)],
    retries=3,
    defer_model_check=True,
)


@research_agent.instructions
def research_scope(ctx: RunContext[Deps]) -> str:
    d = ctx.deps
    out = [
        f"Today is {d.today}. Time window: {d.window_start} to {d.window_end} inclusive. "
        "Only report models released, announced or first rumoured inside this window; "
        "ignore everything else, however notable."
    ]
    if d.skip_known and d.known:
        out.append(
            "These models are already tracked. Do not research or report them, or variants "
            "that differ only in spelling: " + "; ".join(sorted(d.known.values()))
        )
    out.append(
        "Ideas: propose original model concepts that this window's findings suggest are missing, "
        "each citing concrete evidence from this run. They are your proposals, never existing or "
        "planned products."
        if d.include_ideas
        else "Leave ideas empty."
    )
    return "\n\n".join(out)


@research_agent.output_validator
def check_report(ctx: RunContext[Deps], report: ResearchReport) -> ResearchReport:
    d, problems = ctx.deps, []
    for r in report.releases:
        if r.release_date:
            if r.status == "released" and r.release_date > d.today:
                problems.append(f"{r.name}: status 'released' but release_date {r.release_date} is in the future.")
            if r.status == "released" and not (d.window_start <= r.release_date <= d.window_end):
                problems.append(f"{r.name}: released {r.release_date}, outside the window. Remove it.")
            if r.date_precision == "unknown":
                problems.append(f"{r.name}: release_date is set, so date_precision cannot be 'unknown'.")
        if d.skip_known and model_key(r.name) in d.known:
            problems.append(f"{r.name}: already tracked. Remove it.")
        if r.sentiment and r.sentiment.sample_size == 0:
            problems.append(f"{r.name}: sentiment has sample_size 0; gather samples or set sentiment to null.")
        if r.sentiment and r.sentiment.sample_size > 0 and not r.sentiment.source_urls:
            problems.append(f"{r.name}: sentiment needs source_urls.")
        for lr in r.leaderboard_ranks:
            if lr.as_of and lr.as_of > d.today:
                problems.append(f"{r.name}: leaderboard as_of {lr.as_of} is in the future.")
    if problems:
        raise ModelRetry("Fix these issues:\n- " + "\n- ".join(problems))
    return report


# --------------------------------------------------------------------------- #
# Agent 2: refresh (partial updates for known models; small prompt and schema)
# --------------------------------------------------------------------------- #

refresh_agent = Agent(
    DEFAULT_MODEL,
    deps_type=Deps,
    output_type=RefreshResult,
    instructions="You update specific fields for AI models that are already tracked. Do not "
    "re-research anything else about them, and do not look for other models.\n\n" + GROUND_RULES,
    tools=[reddit_discussion],
    capabilities=[WebSearch(local="duckduckgo"), WebFetch(local=True)],
    retries=3,
    defer_model_check=True,
)


@refresh_agent.instructions
def refresh_scope(ctx: RunContext[Deps]) -> str:
    d = ctx.deps
    out = [
        f"Today is {d.today}. Fields to update: {', '.join(d.fields)}. Leave every other field null.",
        "Return exactly one update per model, with its key copied from the prompt.",
    ]
    if "sentiment" in d.fields:
        out.append(f"Sentiment must reflect discussion from {d.window_start} to {d.window_end} only.")
    else:
        out.append("Do not call reddit_discussion.")
    if "benchmarks" in d.fields:
        out.append(
            "Benchmarks: return only results that are new or whose score changed versus the "
            "'have' list in the prompt. Return an empty list if nothing is new. Prioritise "
            "independent evaluations: for any model with few or no independent results, search "
            "third-party leaderboards and evaluators specifically and return what they publish, "
            "with self_reported false. Fill benchmark_id, setup and capability for every result."
        )
    if "rankings" in d.fields:
        out.append(
            "Rankings: return each model's current position on the public leaderboards relevant "
            "to its category, with as_of set to the date shown or today. Empty list if unlisted."
        )
    return "\n".join(out)


@refresh_agent.output_validator
def check_refresh(ctx: RunContext[Deps], result: RefreshResult) -> RefreshResult:
    d, problems = ctx.deps, []
    got = [u.key for u in result.updates]
    if unknown := set(got) - d.batch_keys:
        problems.append(f"Unknown keys {sorted(unknown)}; use only {sorted(d.batch_keys)}.")
    if missing := d.batch_keys - set(got):
        problems.append(f"Missing updates for {sorted(missing)} (use null fields if nothing was found).")
    if len(got) != len(set(got)):
        problems.append("Duplicate keys.")
    for u in result.updates:
        if u.sentiment and (u.sentiment.sample_size == 0 or not u.sentiment.source_urls):
            problems.append(f"{u.key}: sentiment needs samples and source_urls, or must be null.")
        if "sentiment" not in d.fields and u.sentiment is not None:
            problems.append(f"{u.key}: sentiment was not requested; set it to null.")
        if "benchmarks" not in d.fields and u.benchmarks is not None:
            problems.append(f"{u.key}: benchmarks were not requested; set them to null.")
        if "rankings" not in d.fields and u.leaderboard_ranks is not None:
            problems.append(f"{u.key}: rankings were not requested; set leaderboard_ranks to null.")
    if problems:
        raise ModelRetry("Fix these issues:\n- " + "\n- ".join(problems))
    return result


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #


def months_ago(d: date, months: int) -> date:
    y, m = divmod(d.year * 12 + d.month - 1 - months, 12)
    last_day = (date(y + (m == 11), (m + 1) % 12 + 1, 1) - timedelta(days=1)).day
    return date(y, m + 1, min(d.day, last_day))


def windows(today: date, months: int, chunk_months: int) -> list[tuple[date, date]]:
    """Split the look-back period into consecutive chunks, oldest first."""
    out, end, left = [], today, months
    while left > 0:
        step = min(chunk_months, left)
        start = months_ago(end, step)
        out.append((start + timedelta(days=1) if left > step else start, end))
        end, left = start, left - step
    return out[::-1]


def _add_usage(total: Usage, result: Any) -> None:
    u = result.usage
    total.requests += u.requests
    total.input_tokens += u.input_tokens
    total.output_tokens += u.output_tokens


async def run_request(
    req: ResearchRequest,
    *,
    store_path: Path = DEFAULT_STORE,
    model: Any = None,
    gateway: GatewayConfig | None = None,
    max_requests: int | None = None,
    http: httpx.AsyncClient | None = None,
    today: date | None = None,
) -> RunSummary:
    """Run one job against the store. The store is saved after every agent run.

    The model is req.model if set, else `model`, else DEFAULT_MODEL; see resolve_model."""
    today = today or date.today()
    spec = req.model or model
    if req.mode != "rankings":
        model = resolve_model(spec, gateway)  # fail before any work if the model can't be built
    store = Store.load(store_path)
    start = months_ago(today, req.months)
    summary = RunSummary(request=req, model=model_label(spec) if req.mode != "rankings" else "",
                         ran_on=today, window_start=start)
    touched: dict[str, None] = {}
    own_http = http is None
    http = http or httpx.AsyncClient(
        timeout=20, follow_redirects=True, headers={"User-Agent": "model-release-agent/2.0"}
    )

    def deps(**kw: Any) -> Deps:
        return Deps(
            http=http,
            today=today,
            hf_token=os.getenv("HF_TOKEN"),
            reddit_client_id=os.getenv("REDDIT_CLIENT_ID"),
            reddit_client_secret=os.getenv("REDDIT_CLIENT_SECRET"),
            **kw,
        )

    try:
        if req.mode == "rankings":
            pass  # read-only: rankings are computed from the store below
        elif req.mode == "refresh":
            keys = store.stale(list(req.fields), req.stale_days, req.models, today)
            for i in range(0, len(keys), req.batch_size):
                batch = keys[i : i + req.batch_size]
                lines = []
                for k in batch:
                    r = store.models[k].release
                    line = f"- key={k} | {r.name} ({r.developer}) | {r.category}"
                    if "benchmarks" in req.fields:
                        have = ", ".join(
                            f"{b.name}={b.score:g} [{'developer' if b.self_reported else 'independent'}]"
                            for b in r.benchmarks
                        ) or "none"
                        n_ind = sum(not b.self_reported for b in r.benchmarks)
                        line += f" | independent results held: {n_ind} | have: {have}"
                    lines.append(line)
                result = await refresh_agent.run(
                    "Update these models:\n" + "\n".join(lines),
                    deps=deps(window_start=start, window_end=today, batch_keys=set(batch), fields=list(req.fields)),
                    model=model,
                    usage_limits=UsageLimits(request_limit=max_requests or 6 + 4 * len(batch)),
                )
                _add_usage(summary.usage, result)
                for u in result.output.updates:
                    if u.sentiment is not None or u.benchmarks or u.leaderboard_ranks:
                        store.apply(u, today)
                        touched[u.key] = None
                        summary.updated_models.append(store.models[u.key].release.name)
                summary.caveats += result.output.caveats
                store.save(store_path)
        else:
            for w_start, w_end in windows(today, req.months, req.chunk_months):
                result = await research_agent.run(
                    req.query,
                    deps=deps(
                        window_start=w_start,
                        window_end=w_end,
                        known={k: v.release.name for k, v in store.models.items()},
                        skip_known=req.mode == "discover",
                        include_ideas=req.include_ideas,
                    ),
                    model=model,
                    usage_limits=UsageLimits(request_limit=max_requests or 40),
                )
                _add_usage(summary.usage, result)
                rep = result.output
                for r in rep.releases:
                    is_new = store.upsert(r, today)
                    (summary.new_models if is_new else summary.updated_models).append(r.name)
                    touched[model_key(r.name)] = None
                store.ideas += rep.ideas
                summary.ideas += rep.ideas
                summary.overview.append(f"{w_start} to {w_end}: {rep.overview}")
                summary.caveats += rep.caveats
                store.save(store_path)
    finally:
        if own_http:
            await http.aclose()
    summary.releases = [store.models[k].release for k in touched]
    summary.rankings = store.rankings()
    in_scope = (
        [sm.release for sm in store.models.values()] if req.report_scope == "store" else summary.releases
    )
    names = {r.name for r in in_scope}
    summary.changes = [
        c for c in store.changes(today - timedelta(days=req.changes_days)) if c.model in names
    ]
    if req.report:
        summary.report_content = render_report(summary, store, in_scope, req.report_format)
    return summary


# --------------------------------------------------------------------------- #
# A2A server: lets an upstream agent trigger jobs
# --------------------------------------------------------------------------- #


def parse_a2a_message(parts: list[dict[str, Any]]) -> ResearchRequest:
    """A data part or JSON text is a ResearchRequest; plain text is a discover query."""
    for part in parts:
        if isinstance(part.get("data"), dict):
            return ResearchRequest.model_validate(part["data"])
    text = " ".join(p["text"] for p in parts if p.get("text")).strip()
    if text.startswith("{"):
        return ResearchRequest.model_validate_json(text)
    return ResearchRequest(query=text) if text else ResearchRequest()


def build_a2a_app(
    *,
    store_path: Path = DEFAULT_STORE,
    model: Any = None,
    allowed_models: list[str] | None = None,
    url: str = "http://localhost:8000",
    **run_kwargs: Any,
):
    """ASGI app speaking A2A. Jobs run one at a time, so store writes never overlap.

    A request may pick its own model (ResearchRequest.model) if it matches one of `allowed_models`
    (fnmatch patterns, e.g. 'gateway:*'). None allows any model; [] allows only the server default."""
    from fasta2a import FastA2A, Skill, Worker
    from fasta2a.broker import InMemoryBroker
    from fasta2a.schema import Artifact, Message, Part
    from fasta2a.storage import InMemoryStorage

    class ResearchWorker(Worker[list[Any]]):
        async def run_task(self, params: Any) -> None:
            task = await self.storage.load_task(params["id"])
            if task is None or task["status"]["state"] != "submitted":
                raise ValueError(f"Task {params['id']} is missing or already processed")
            await self.storage.update_task(task["id"], state="working")
            await self.publish_status(task["id"], task["context_id"], "working")

            def reply(text: str) -> list[Message]:
                return [Message(role="agent", parts=[Part(text=text)], message_id=str(uuid.uuid4()))]

            user = [m for m in task.get("history", []) if m["role"] == "user"]
            try:
                req = parse_a2a_message(user[-1]["parts"] if user else [])
            except (ValidationError, ValueError) as e:
                # A bad request is the caller's error: fail with a reason it can act on.
                msg = f"Invalid ResearchRequest: {e}. Schema: {json.dumps(ResearchRequest.model_json_schema())}"
                await self.storage.update_task(task["id"], state="failed", new_messages=reply(msg))
                return
            if req.model and allowed_models is not None and not any(
                fnmatch.fnmatchcase(req.model, pat) for pat in allowed_models
            ):
                msg = (f"Model {req.model!r} is not allowed on this server. Allowed: "
                       f"{', '.join(allowed_models) or 'only the default'}; omit 'model' to use the default "
                       f"({model_label(model)}).")
                await self.storage.update_task(task["id"], state="failed", new_messages=reply(msg))
                return
            try:
                summary = await run_request(req, store_path=store_path, model=model, **run_kwargs)
            except Exception as e:
                await self.storage.update_task(
                    task["id"], state="failed", new_messages=reply(f"Run failed: {type(e).__name__}: {e}")
                )
                return
            artifact = Artifact(
                artifact_id=str(uuid.uuid4()),
                name="run_summary",
                parts=[
                    Part(text=summary_line(summary)),
                    Part(
                        data={"result": summary.model_dump(mode="json", exclude={"report_content"})},
                        metadata={"json_schema": RunSummary.model_json_schema()},
                    ),
                ],
            )
            artifacts = [artifact]
            if summary.report_content:
                html_report = req.report_format == "html"
                artifacts.append(Artifact(
                    artifact_id=str(uuid.uuid4()),
                    name="report",
                    description=f"{'Self-contained HTML' if html_report else 'Markdown'} report with the data in tables",
                    parts=[Part(text=summary.report_content,
                                media_type="text/html" if html_report else "text/markdown",
                                filename=f"model_report_{summary.ran_on}.{'html' if html_report else 'md'}")],
                ))
            await self.storage.update_task(
                task["id"], state="completed", new_artifacts=artifacts, new_messages=reply(summary_line(summary))
            )
            for a in artifacts:
                await self.publish_artifact(task["id"], task["context_id"], a)

        async def cancel_task(self, params: Any) -> None:
            pass

        def build_message_history(self, history: list[Any]) -> list[Any]:
            return history

        def build_artifacts(self, result: Any) -> list[Any]:
            return []

    storage, broker = InMemoryStorage(), InMemoryBroker()
    worker = ResearchWorker(broker=broker, storage=storage)

    @asynccontextmanager
    async def lifespan(app: Any):
        async with app.task_manager, worker.run():
            yield

    schema = json.dumps(ResearchRequest.model_json_schema())
    return FastA2A(
        storage=storage,
        broker=broker,
        name="model-release-research",
        url=url,
        version="2.0.0",
        description="Researches AI model releases (dates, benchmarks, sentiment, ideas) and keeps a store "
        "of known models. Send a JSON ResearchRequest as text or as a data part; plain text runs a "
        f"'discover' job with that text as the query. ResearchRequest schema: {schema}",
        skills=[
            Skill(
                id="discover",
                name="Discover new model releases",
                description="Find models released in the last N months that are not yet tracked.",
                tags=["research", "ai-models"],
                examples=['{"mode": "discover", "months": 1}', "open-weight coding models"],
                input_modes=["application/json", "text/plain"],
                output_modes=["application/json", "text/plain", "text/markdown", "text/html"],
            ),
            Skill(
                id="backfill",
                name="Backfill history",
                description="Research every notable release over a long window, in chunks.",
                tags=["research", "ai-models", "backfill"],
                examples=['{"mode": "full", "months": 12, "chunk_months": 3}'],
                input_modes=["application/json"],
                output_modes=["application/json", "text/plain", "text/markdown", "text/html"],
            ),
            Skill(
                id="rankings",
                name="Rankings by category",
                description="Return per-category rankings, categories and strengths of tracked models. "
                "Read-only and instant: no model calls.",
                tags=["rankings", "ai-models"],
                examples=['{"mode": "rankings"}',
                          '{"mode": "rankings", "report": true, "report_scope": "store", "report_format": "html"}'],
                input_modes=["application/json"],
                output_modes=["application/json", "text/plain", "text/markdown", "text/html"],
            ),
            Skill(
                id="refresh",
                name="Refresh tracked models",
                description="Update only sentiment, benchmarks and/or leaderboard rankings for tracked models.",
                tags=["sentiment", "benchmarks", "rankings", "ai-models"],
                examples=['{"mode": "refresh", "fields": ["sentiment", "rankings"], "stale_days": 7}'],
                input_modes=["application/json"],
                output_modes=["application/json", "text/plain", "text/markdown", "text/html"],
            ),
        ],
        lifespan=lifespan,
    )


# --------------------------------------------------------------------------- #
# Output and CLI
# --------------------------------------------------------------------------- #


def summary_line(s: RunSummary) -> str:
    return (
        f"{s.request.mode} run on {s.ran_on} (since {s.window_start}): {len(s.new_models)} new, "
        f"{len(s.updated_models)} updated; {s.usage.requests} model requests"
        f"{f' to {s.model}' if s.model else ''}, "
        f"{s.usage.input_tokens:,} input / {s.usage.output_tokens:,} output tokens."
    )


def to_markdown(s: RunSummary) -> str:
    out = [f"# AI model releases - {s.request.mode} run", f"_{summary_line(s)}_", ""]
    out += s.overview
    if s.releases:
        out += ["", "## Models touched by this run"]
    for r in sorted(s.releases, key=lambda r: r.release_date or date.min, reverse=True):
        when = r.release_date.isoformat() if r.release_date else "date unknown"
        tag = "NEW" if r.name in s.new_models else "updated"
        out += ["", f"### {r.name} - {r.developer} [{tag}]",
                f"{r.category} | {r.openness} | {r.status} | {when} ({r.date_precision})", "", r.summary]
        if r.strengths:
            out += ["", "**Performs well in:**"] + [f"- {x.feature}: {x.evidence}" for x in r.strengths]
        if r.leaderboard_ranks:
            out += ["", "**Leaderboards:** " + "; ".join(
                f"#{x.rank}{f' of {x.out_of}' if x.out_of else ''} {x.leaderboard} ({x.track}"
                f"{f', {x.as_of}' if x.as_of else ''})" for x in sorted(r.leaderboard_ranks, key=lambda x: x.rank)
            )]
        if r.benchmarks:
            out += ["", "| Benchmark | Score | Source |", "|---|---|---|"]
            out += [
                f"| {b.name} | {b.score:g}{b.unit} | [{'developer' if b.self_reported else 'independent'}]({b.source_url}) |"
                for b in r.benchmarks
            ]
        if x := r.sentiment:
            out += ["", f"**Sentiment:** {x.label} ({x.score:+.2f}, confidence {x.confidence:.0%}, n={x.sample_size})"]
            if x.praise:
                out.append("- Praise: " + "; ".join(x.praise))
            if x.criticism:
                out.append("- Criticism: " + "; ".join(x.criticism))
        out.append("Sources: " + ", ".join(str(u) for u in r.source_urls))
    ranked = {cap: [e for e in es if e.status == "ranked"] for cap, es in s.rankings.items()}
    if any(ranked.values()):
        out += ["", "## Rankings by capability (all tracked models)",
                "_From independent results only: win rate = share of head-to-head comparisons won on the same "
                "benchmark and setup, or the same leaderboard. Use --report for unranked models, developer claims "
                "and flags._"]
        for cap, entries in ranked.items():
            if not entries:
                continue
            out += ["", f"### {cap}", "| # | Model | Win rate | Comparisons | Confidence | Reviews | Flags |",
                    "|---|---|---|---|---|---|---|"]
            out += [
                f"| {e.rank} | {e.name} ({e.developer}) | {e.win_rate:g}% | {e.matchups:g} | {e.confidence} | "
                f"{e.sentiment or '-'} | {'; '.join(e.flags) or '-'} |"
                for e in entries
            ]
    if s.ideas:
        out += ["", "## Model ideas (proposals, not announced products)"]
        for i in s.ideas:
            out += ["", f"### {i.title} ({i.feasibility})", i.concept, f"- Gap: {i.gap_addressed}"]
            out += [f"- Evidence: {e}" for e in i.enabling_evidence]
            out += [f"- Risk: {x}" for x in i.risks]
    if s.caveats:
        out += ["", "## Caveats"] + [f"- {c}" for c in s.caveats]
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# Table report: one set of tables, rendered as markdown or self-contained HTML
# --------------------------------------------------------------------------- #

ReportFormat = Literal["markdown", "html"]


@dataclass
class Cell:
    text: Any = None
    url: str | None = None
    tone: str | None = None  # html badge colour: good / warn / bad / info / muted / tag
    sort: Any = None  # sort key when it differs from the text (numbers, dates)
    meter: float | None = None  # 0..1 fill for an html bar (sentiment, composite)


@dataclass
class Section:
    title: str
    headers: list[str] = field(default_factory=list)
    rows: list[list[Cell]] = field(default_factory=list)
    note: str | None = None
    level: int = 2
    empty: str | None = None  # shown when there are no rows
    footer: str | None = None  # shown after the table


@dataclass
class Report:
    title: str
    subtitle: str
    stats: list[tuple[str, Any]]
    sections: list[Section]
    caveats: list[str]


def _when(r: ModelRelease) -> str | None:
    if not r.release_date:
        return None
    d = r.release_date
    return {"month": d.strftime("%Y-%m"), "quarter": f"{d.year} Q{(d.month - 1) // 3 + 1}",
            "year": str(d.year)}.get(r.date_precision, d.isoformat())


def _sentiment_tone(score: float) -> str:
    return "good" if score >= 0.25 else "bad" if score <= -0.25 else "warn"


_TONES = {
    "open_source": "good", "open_weights": "info", "proprietary": "muted",
    "released": "good", "announced": "info", "rumoured": "warn",
    "near_term": "good", "medium_term": "info", "speculative": "warn",
}


_CAP_ORDER = ["coding", "agentic", "reasoning", "math", "general", "chat", "knowledge", "long_context",
              "retrieval", "multimodal", "security", "efficiency", "image", "video", "speech", "other"]


def _version_deltas(prev: ModelRelease, cur: ModelRelease) -> tuple[str | None, str | None]:
    """Changes on results both versions share (same benchmark, setup and reporter)."""
    old = {_bkey(b): b for b in prev.benchmarks}
    parts, score = [], 0
    for b in cur.benchmarks:
        o = old.get(_bkey(b))
        if not o or o.unit != b.unit:
            continue
        d = _better(b.score, o.score, b.higher_is_better)
        score += {"better": 1, "worse": -1, "same": 0}[d]
        parts.append(f"{b.name} {_fmt_score(o.score, o.unit)} → {_fmt_score(b.score, b.unit)} ({b.score - o.score:+g})")
    if not parts:
        return None, None
    return "; ".join(parts[:4]), "good" if score > 0 else "bad" if score < 0 else "muted"


def build_report(s: RunSummary, store: Store, releases: list[ModelRelease]) -> Report:
    """Collect the report's tables once, so every format shows the same data."""
    by_store = s.request.report_scope == "store"
    rs = sorted(releases, key=lambda r: (r.release_date or date.min, r.name), reverse=True)
    new = set(s.new_models)
    sec: list[Section] = []

    models = Section(f"Models ({len(rs)})", empty="No models in scope.", headers=[
        "Model", "Developer", "Family", "Version", "Category", "Openness", "Status", "Released", "Params",
        "Context", "Sentiment", "Performs well in"] + ([] if by_store else ["Run"]))
    for r in rs:
        row = [Cell(r.name), Cell(r.developer), Cell(r.family),
               Cell(" ".join(x for x in (r.version, r.variant) if x) or None, sort=".".join(map(str, version_key(r.version)))),
               Cell(_pretty(r.category), tone="tag"),
               Cell(_pretty(r.openness), tone=_TONES[r.openness]), Cell(r.status, tone=_TONES[r.status]),
               Cell(_when(r), sort=r.release_date.isoformat() if r.release_date else ""), Cell(r.parameters),
               Cell(f"{r.context_window:,}" if r.context_window else None, sort=r.context_window or 0),
               Cell(sentiment_text(r.sentiment), tone=_sentiment_tone(r.sentiment.score), sort=r.sentiment.score)
               if r.sentiment else Cell(sort=-2),
               Cell(", ".join(x.feature for x in r.strengths[:3]))]
        if not by_store:
            row.append(Cell("new", tone="info") if r.name in new else Cell("updated", tone="muted"))
        models.rows.append(row)
    sec.append(models)

    if s.rankings:
        sec.append(Section(
            "Rankings by capability",
            note="Across all tracked models, from independent results only. Two models are compared only on the "
            "same benchmark run the same way (or the same leaderboard); win rate is the share of those "
            "head-to-head comparisons a model won, with leaderboard comparisons counting double. A model needs "
            "4+ independent comparisons to be ranked. Developer-reported comparisons are shown as unverified "
            "claims and never affect the rank. Unranked models are listed alphabetically.",
        ))
        status_tone = {"ranked": "good", "unverified": "warn", "insufficient": "muted"}
        for cap in sorted(s.rankings, key=lambda c: _CAP_ORDER.index(c) if c in _CAP_ORDER else 99):
            entries = [e for e in s.rankings[cap] if e.status != "insufficient"]
            thin = [e.name for e in s.rankings[cap] if e.status == "insufficient"]
            n_ranked = sum(e.status == "ranked" for e in entries)
            sec.append(Section(
                f"{_pretty(cap).capitalize()}: {n_ranked} ranked, {len(entries) - n_ranked} unverified", level=3,
                empty="No model has comparable results for this capability yet.",
                footer=f"Also tested, but no comparable result from another model ({len(thin)}): "
                       + ", ".join(thin) if thin else None,
                headers=["#", "Model", "Status", "Win rate", "Developer claims", "Reviews", "Flags",
                         "Independent comparisons", "Independent evidence"],
                rows=[[Cell(e.rank, sort=e.rank if e.rank is not None else 10**6), Cell(e.name),
                       Cell(f"{e.status}" + (f" · {e.confidence} confidence" if e.confidence else ""),
                            tone=status_tone[e.status], sort={"ranked": 0, "unverified": 1, "insufficient": 2}[e.status]),
                       Cell(f"{e.win_rate:g}%" if e.win_rate is not None and e.status == "ranked" else None,
                            sort=e.win_rate if e.status == "ranked" and e.win_rate is not None else -1,
                            meter=e.win_rate / 100 if e.status == "ranked" and e.win_rate is not None else None),
                       Cell(f"won {e.claimed_wins} of {e.claimed_matchups} (unverified)" if e.claimed_matchups else None,
                            sort=e.claimed_matchups),
                       Cell(e.sentiment, tone=None),
                       Cell("; ".join(e.flags), tone="bad" if any("reviews" in f for f in e.flags) else
                            "muted" if e.flags else None),
                       Cell(f"{e.matchups:g}" if e.matchups else None, sort=e.matchups),
                       Cell("; ".join(e.evidence))]
                      for e in entries]))

    bench = [(b, r) for r in rs for b in r.benchmarks]
    if bench:
        bench.sort(key=lambda br: (br[0].capability or "", br[0].benchmark_id or "", setup_key(br[0].setup),
                                   -br[0].score if br[0].higher_is_better else br[0].score))
        sec.append(Section(
            "Benchmarks", ["Capability", "Benchmark", "Setup", "Model", "Score", "Reported by", "Source"],
            note="Grouped by benchmark and setup, best first. Only rows with the same benchmark and setup are "
            "comparable. Developer-reported results are unverified.",
            rows=[[Cell(_pretty(b.capability or "other"), tone="tag"), Cell(b.name), Cell(b.setup), Cell(r.name),
                   Cell(_fmt_score(b.score, b.unit) + ("" if b.higher_is_better else " (lower is better)"), sort=b.score),
                   Cell("developer (unverified)", tone="warn") if b.self_reported else Cell("independent", tone="good"),
                   Cell("link", url=str(b.source_url))] for b, r in bench]))

    boards = [(x, r) for r in rs for x in r.leaderboard_ranks]
    if boards:
        boards.sort(key=lambda xr: (xr[0].leaderboard.lower(), xr[0].track.lower(), xr[0].rank))
        sec.append(Section(
            "Leaderboard positions", ["Leaderboard", "Track", "Rank", "Model", "Score", "As of", "Source"],
            rows=[[Cell(x.leaderboard), Cell(x.track),
                   Cell(f"{x.rank}" + (f" / {x.out_of}" if x.out_of else ""), sort=x.rank), Cell(r.name),
                   Cell(f"{x.score:g}" if x.score is not None else None, sort=x.score),
                   Cell(x.as_of.isoformat() if x.as_of else None), Cell("link", url=str(x.source_url))]
                  for x, r in boards]))

    senti = sorted((r for r in rs if r.sentiment), key=lambda r: r.sentiment.score, reverse=True)
    if senti:
        sec.append(Section(
            "Community sentiment", ["Model", "Label", "Score", "Confidence", "Samples", "Praise", "Criticism"],
            note="Fewer than 5 samples or under 40% confidence is a weak signal.",
            rows=[[Cell(r.name), Cell(_pretty(x.label), tone=_sentiment_tone(x.score)),
                   Cell(f"{x.score:+.2f}", sort=x.score, meter=(x.score + 1) / 2),
                   Cell(f"{x.confidence:.0%}", sort=x.confidence, meter=x.confidence), Cell(x.sample_size, sort=x.sample_size),
                   Cell("; ".join(x.praise[:3])), Cell("; ".join(x.criticism[:3]))]
                  for r in senti if (x := r.sentiment)]))

    in_scope = {family_key(r) for r in rs}
    fams = {f: ms for f, ms in store.families().items() if family_key(ms[0].release) in in_scope}
    if fams:
        succ = store.successors()
        key_of = {id(sm): k for k, sm in store.models.items()}
        sec.append(Section(
            "Model families", note="Tracked versions of each product line, oldest first. 'vs previous' compares "
            "results both versions share (same benchmark, setup and reporter) with the previous version of the "
            "same line (same variant), or the previous family member if there is none."))
        for fam, members in fams.items():
            rows = []
            for i, sm in enumerate(members):
                r = sm.release
                prev = next((m.release for m in reversed(members[:i])
                             if (m.release.variant or "").lower() == (r.variant or "").lower()), None)
                prev = prev or (members[i - 1].release if i else None)
                delta, tone = _version_deltas(prev, r) if prev else (None, None)
                k = key_of[id(sm)]
                rows.append([Cell(r.name), Cell(r.version, sort=".".join(map(str, version_key(r.version)))),
                             Cell(r.variant), Cell(_when(r), sort=r.release_date.isoformat() if r.release_date else ""),
                             Cell("superseded", tone="muted") if k in succ else Cell(r.status, tone=_TONES[r.status]),
                             Cell(len(r.benchmarks), sort=len(r.benchmarks)),
                             Cell(sentiment_text(r.sentiment), tone=_sentiment_tone(r.sentiment.score)
                                  if r.sentiment else None),
                             Cell(f"vs {prev.name}: {delta}" if delta else ("no shared results with previous"
                                  if prev else None), tone=tone)])
            sec.append(Section(fam, level=3, headers=["Model", "Version", "Variant", "Released", "Status", "Results",
                                                      "Reviews", "vs previous"], rows=rows))

    since = s.ran_on - timedelta(days=s.request.changes_days)
    sec.append(Section(
        f"Changes since {since}", ["Date", "Model", "Change", "What", "Before", "After"],
        empty="No changes recorded in this period. History is tracked from the first run of this version "
              "of the script; earlier data is the baseline.",
        rows=[[Cell(c.on.isoformat()), Cell(c.model), Cell(c.kind, tone="info" if c.before is None else "tag"),
               Cell(c.item), Cell(c.before),
               Cell(c.after + {"better": " ▲", "worse": " ▼"}.get(c.direction or "", ""),
                    tone={"better": "good", "worse": "bad"}.get(c.direction or ""))] for c in s.changes]))

    if s.ideas:
        sec.append(Section(
            "Model ideas", ["Idea", "Feasibility", "Gap addressed", "Concept"],
            note="Proposals drawn from the research, not announced products.",
            rows=[[Cell(i.title), Cell(_pretty(i.feasibility), tone=_TONES[i.feasibility]),
                   Cell(i.gap_addressed), Cell(i.concept)] for i in s.ideas]))

    scope = "all tracked models" if by_store else "models touched by this run"
    stats: list[tuple[str, Any]] = [("Models", len(rs))]
    if not by_store:
        stats += [("New", len(s.new_models)), ("Updated", len(s.updated_models))]
    stats += [("Independent results", sum(not b.self_reported for b, _ in bench)),
              ("Developer-reported", sum(b.self_reported for b, _ in bench)),
              ("Ranked (any capability)", len({e.name for es in s.rankings.values() for e in es if e.status == "ranked"})),
              ("Changes", len(s.changes))]
    return Report(
        title=f"AI model release report - {s.ran_on}",
        subtitle=f"{summary_line(s)} Report covers {scope}.",
        stats=stats, sections=sec, caveats=list(s.caveats),
    )


def _md_cell(c: Cell) -> str:
    """One markdown table cell: '-' for empty, no pipes or line breaks."""
    if c.text is None or c.text == "":
        return "-"
    text = " ".join(str(c.text).replace("|", "\\|").split())
    return f"[{text}]({c.url})" if c.url else text


def report_markdown(rep: Report) -> str:
    out = [f"# {rep.title}", f"_{rep.subtitle}_"]
    for sc in rep.sections:
        out += ["", "#" * sc.level + " " + sc.title]
        if sc.note:
            out += [f"_{sc.note}_"]
        if sc.headers and sc.rows:
            out += ["", "| " + " | ".join(sc.headers) + " |", "|" + "---|" * len(sc.headers)]
            out += ["| " + " | ".join(_md_cell(c) for c in row) + " |" for row in sc.rows]
        elif sc.empty:
            out += [sc.empty]
        if sc.footer:
            out += ["", f"_{sc.footer}_"]
    if rep.caveats:
        out += ["", "## Caveats"] + [f"- {' '.join(c.split())}" for c in rep.caveats]
    return "\n".join(out) + "\n"


_HTML_CSS = """
:root{--bg:#f6f7f9;--card:#fff;--fg:#14171f;--muted:#5d6472;--line:#e4e7ec;--head:#f1f3f6;--accent:#4f46e5;
--good:#0f7b4f;--good-bg:#e3f5ec;--warn:#9a5b00;--warn-bg:#fdf1dc;--bad:#b42318;--bad-bg:#fde8e6;
--info:#2f54c8;--info-bg:#e6edfd;--muted-bg:#eef0f3;--tag:#5b3fb8;--tag-bg:#efeafd;--shadow:0 1px 2px rgba(16,24,40,.06),0 1px 3px rgba(16,24,40,.08)}
@media (prefers-color-scheme:dark){:root{--bg:#0e1116;--card:#161b22;--fg:#e6e9ef;--muted:#99a1b0;--line:#272e38;--head:#1c222b;
--accent:#8b85ff;--good:#5fd39b;--good-bg:#12321f;--warn:#f0b65a;--warn-bg:#3a2a10;--bad:#ff8a80;--bad-bg:#3b1715;
--info:#8fb0ff;--info-bg:#17264a;--muted-bg:#232a34;--tag:#c3b2ff;--tag-bg:#2a2148;--shadow:none}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;-webkit-font-smoothing:antialiased}
.wrap{max-width:1280px;margin:0 auto;padding:40px 24px 64px}
header h1{margin:0 0 6px;font-size:28px;letter-spacing:-.02em}
header p{margin:0;color:var(--muted)}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:24px 0}
.stat{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px;box-shadow:var(--shadow)}
.stat b{display:block;font-size:24px;font-variant-numeric:tabular-nums;letter-spacing:-.02em}
.stat span{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.06em}
nav{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 24px}
nav a{color:var(--fg);text-decoration:none;background:var(--card);border:1px solid var(--line);border-radius:999px;padding:5px 12px;font-size:13px}
nav a:hover{border-color:var(--accent);color:var(--accent)}
section{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:20px;margin:0 0 20px;box-shadow:var(--shadow)}
section.sub{margin:16px 0 0;padding:0;border:0;box-shadow:none;background:none}
h2{margin:0 0 4px;font-size:18px;letter-spacing:-.01em}
h3{margin:0 0 8px;font-size:15px}
.note{margin:0 0 12px;color:var(--muted);font-size:13px}
.scroll{overflow-x:auto;border:1px solid var(--line);border-radius:10px}
table{border-collapse:collapse;width:max-content;min-width:100%}
th,td{padding:9px 12px;text-align:left;vertical-align:top;border-bottom:1px solid var(--line);max-width:340px}
td:nth-child(-n+2){min-width:90px}
.note.foot{margin:10px 0 0}
tr:last-child td{border-bottom:0}
th{background:var(--head);font-size:12px;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:.05em;
white-space:nowrap;cursor:pointer;user-select:none;position:sticky;top:0}
th:hover{color:var(--fg)}
th[aria-sort=ascending]::after{content:" \\25B2";font-size:9px}
th[aria-sort=descending]::after{content:" \\25BC";font-size:9px}
tbody tr:hover td{background:color-mix(in srgb,var(--accent) 5%,transparent)}
td:first-child{font-weight:600}
td.num{font-variant-numeric:tabular-nums;white-space:nowrap}
.dash{color:var(--muted)}
a{color:var(--accent)}
.b{display:inline-block;padding:1px 8px;border-radius:999px;font-size:12px;font-weight:500;white-space:nowrap}
.b.long{white-space:normal;border-radius:8px;padding:3px 8px}
.good{color:var(--good);background:var(--good-bg)}.warn{color:var(--warn);background:var(--warn-bg)}
.bad{color:var(--bad);background:var(--bad-bg)}.info{color:var(--info);background:var(--info-bg)}
.muted{color:var(--muted);background:var(--muted-bg)}.tag{color:var(--tag);background:var(--tag-bg)}
.meter{display:flex;align-items:center;gap:8px}
.meter i{display:block;width:64px;height:6px;border-radius:3px;background:var(--muted-bg);overflow:hidden;flex:none}
.meter i::before{content:"";display:block;height:100%;width:var(--w);background:var(--accent);border-radius:3px}
ul.caveats{margin:0;padding-left:20px;color:var(--muted)}
footer{color:var(--muted);font-size:12px;text-align:center;margin-top:32px}
@media print{body{background:#fff}section,.stat{box-shadow:none;break-inside:avoid}nav{display:none}th{position:static}}
"""

_HTML_JS = """
document.querySelectorAll("table").forEach(t=>{t.querySelectorAll("th").forEach((th,i)=>th.addEventListener("click",()=>{
const asc=th.getAttribute("aria-sort")!=="ascending";t.querySelectorAll("th").forEach(h=>h.removeAttribute("aria-sort"));
th.setAttribute("aria-sort",asc?"ascending":"descending");const b=t.tBodies[0],rows=[...b.rows];
const key=r=>{const c=r.cells[i],v=c.dataset.sort??c.textContent.trim();return v};
const num=rows.every(r=>{const v=key(r);return v===""||!isNaN(v)});
rows.sort((x,y)=>{let a=key(x),c=key(y);if(num){a=a===""?-Infinity:+a;c=c===""?-Infinity:+c;return asc?a-c:c-a}
return asc?a.localeCompare(c):c.localeCompare(a)});rows.forEach(r=>b.appendChild(r))}))});
"""


def _html_cell(c: Cell) -> str:
    import html as h

    attrs = f' data-sort="{h.escape(str(c.sort))}"' if c.sort is not None else ""
    if c.text is None or c.text == "":
        return f'<td{attrs}><span class="dash">-</span></td>'
    text = h.escape(" ".join(str(c.text).split()))
    if c.url:
        inner = f'<a href="{h.escape(c.url)}" target="_blank" rel="noopener noreferrer">{text}</a>'
    elif c.tone:
        inner = f'<span class="b {c.tone}{" long" if len(text) > 40 else ""}">{text}</span>'
    else:
        inner = text
    if c.meter is not None:
        inner = f'<span class="meter"><i style="--w:{max(0.0, min(1.0, c.meter)) * 100:.0f}%"></i>{inner}</span>'
    cls = ' class="num"' if isinstance(c.sort, (int, float)) and not c.tone else ""
    return f"<td{cls}{attrs}>{inner}</td>"


def report_html(rep: Report) -> str:
    """A single self-contained HTML page: inline CSS and JS, no external requests."""
    import html as h

    def anchor(t: str) -> str:
        return re.sub(r"[^a-z0-9]+", "-", t.lower()).strip("-")

    body = [f"<header><h1>{h.escape(rep.title)}</h1><p>{h.escape(rep.subtitle)}</p></header>",
            '<div class="stats">' + "".join(
                f'<div class="stat"><b>{h.escape(str(v))}</b><span>{h.escape(k)}</span></div>' for k, v in rep.stats
            ) + "</div>"]
    tops = [sc for sc in rep.sections if sc.level == 2] + ([Section("Caveats")] if rep.caveats else [])
    body.append("<nav>" + "".join(f'<a href="#{anchor(sc.title)}">{h.escape(sc.title)}</a>' for sc in tops) + "</nav>")
    open_section = False
    for sc in rep.sections:
        if sc.level == 2:
            if open_section:
                body.append("</section>")
            body.append(f'<section id="{anchor(sc.title)}"><h2>{h.escape(sc.title)}</h2>')
            open_section = True
        else:
            body.append(f'<section class="sub"><h3>{h.escape(sc.title)}</h3>')
        if sc.note:
            body.append(f'<p class="note">{h.escape(sc.note)}</p>')
        if sc.headers and sc.rows:
            body.append('<div class="scroll"><table><thead><tr>'
                        + "".join(f"<th>{h.escape(x)}</th>" for x in sc.headers) + "</tr></thead><tbody>"
                        + "".join("<tr>" + "".join(_html_cell(c) for c in row) + "</tr>" for row in sc.rows)
                        + "</tbody></table></div>")
        elif sc.empty:
            body.append(f'<p class="note">{h.escape(sc.empty)}</p>')
        if sc.footer:
            body.append(f'<p class="note foot">{h.escape(sc.footer)}</p>')
        if sc.level != 2:
            body.append("</section>")
    if open_section:
        body.append("</section>")
    if rep.caveats:
        body.append('<section id="caveats"><h2>Caveats</h2><ul class="caveats">'
                    + "".join(f"<li>{h.escape(c)}</li>" for c in rep.caveats) + "</ul></section>")
    body.append("<footer>Generated by model_release_agent.py. Click a column header to sort.</footer>")
    return (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta name="color-scheme" content="light dark">'
        f"<title>{h.escape(rep.title)}</title><style>{_HTML_CSS}</style></head>"
        f'<body><div class="wrap">{"".join(body)}</div><script>{_HTML_JS}</script></body></html>\n'
    )


def render_report(s: RunSummary, store: Store, releases: list[ModelRelease], fmt: ReportFormat = "markdown") -> str:
    rep = build_report(s, store, releases)
    return report_html(rep) if fmt == "html" else report_markdown(rep)


def main() -> None:
    p = argparse.ArgumentParser(description="Research and track AI model releases.")
    p.add_argument("query", nargs="?", default=DEFAULT_QUERY, help="Scope for full/discover runs")
    p.add_argument("--mode", choices=["full", "discover", "refresh", "rankings"], default="discover")
    p.add_argument("--months", type=int, default=1, help="Look back this many months (default 1)")
    p.add_argument("--chunk-months", type=int, default=3, help="full/discover: chunk size for long windows")
    p.add_argument("--fields", nargs="+", choices=["sentiment", "benchmarks", "rankings"], default=["sentiment"],
                   help="refresh: fields to update")
    p.add_argument("--models", nargs="+", help="refresh: only these model names")
    p.add_argument("--stale-days", type=int, default=0, help="refresh: skip models updated within N days")
    p.add_argument("--batch-size", type=int, default=5, help="refresh: models per agent run")
    p.add_argument("--no-ideas", action="store_true", help="full/discover: skip model ideas")
    p.add_argument("--store", type=Path, default=DEFAULT_STORE, help="JSON store path")
    p.add_argument("--model", default=None,
                   help=f"Pydantic AI model string, or gateway:<model id> for the OpenAI-compatible gateway "
                   f"(default {DEFAULT_MODEL})")
    p.add_argument("--gateway-url", default=None,
                   help="OpenAI-compatible gateway base URL, e.g. http://localhost:4000/v1 (env MODEL_GATEWAY_URL); "
                   "the API key is read from MODEL_GATEWAY_API_KEY")
    p.add_argument("--gateway-output", choices=list(get_args(GatewayOutput)), default=None,
                   help="gateway: how structured output is requested (env MODEL_GATEWAY_OUTPUT, default auto)")
    p.add_argument("--list-models", action="store_true", help="List the models the gateway serves, then exit")
    p.add_argument("--allowed-models", nargs="*", default=None, metavar="PATTERN",
                   help="--serve: models A2A requests may choose, as glob patterns (e.g. 'gateway:*'). "
                   "Default: any. Pass the flag with no patterns to allow only the default.")
    p.add_argument("--max-requests", type=int, default=None, help="Cap on model round-trips per agent run")
    p.add_argument("--json", action="store_true", help="Emit the RunSummary as JSON")
    p.add_argument("--report", nargs="?", const="-", metavar="FILE",
                   help="Write a report with the data in tables to FILE (or stdout if no FILE)")
    p.add_argument("--report-format", choices=["markdown", "html"], default=None,
                   help="report: markdown, or a self-contained HTML page "
                   "(default: html if FILE ends in .html/.htm, else markdown)")
    p.add_argument("--changes-days", type=int, default=30,
                   help="report: list changes recorded in the last N days (default 30)")
    p.add_argument("--report-scope", choices=["run", "store"], default="run",
                   help="report: models touched by this run (default) or every tracked model")
    p.add_argument("--serve", action="store_true", help="Run as an A2A server instead of a one-off job")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    try:
        gateway = GatewayConfig.from_env(base_url=a.gateway_url, output=a.gateway_output)
    except ValueError as e:
        p.error(str(e))

    if a.list_models:
        try:
            print("\n".join(f"{GATEWAY_PREFIX}{m}" for m in list_gateway_models(gateway)))
        except (ValueError, httpx.HTTPError) as e:
            sys.exit(f"Could not list gateway models: {e}")
        return

    if a.serve:
        import uvicorn

        try:
            resolve_model(a.model, gateway)  # fail at startup, not on the first job
        except ValueError as e:
            p.error(str(e))
        app = build_a2a_app(
            store_path=a.store, model=a.model, allowed_models=a.allowed_models, url=f"http://{a.host}:{a.port}",
            gateway=gateway, max_requests=a.max_requests,
        )
        uvicorn.run(app, host=a.host, port=a.port)
        return

    fmt = a.report_format or (
        "html" if a.report and a.report.lower().endswith((".html", ".htm")) else "markdown"
    )
    req = ResearchRequest(
        mode=a.mode, query=a.query, months=a.months, chunk_months=a.chunk_months, fields=a.fields,
        models=a.models, stale_days=a.stale_days, batch_size=a.batch_size, include_ideas=not a.no_ideas,
        report=a.report is not None, report_scope=a.report_scope, report_format=fmt,
        changes_days=a.changes_days,
    )
    if req.mode != "rankings":
        try:
            resolve_model(a.model, gateway)
        except ValueError as e:
            p.error(str(e))
    summary = asyncio.run(run_request(req, store_path=a.store, model=a.model, gateway=gateway,
                                      max_requests=a.max_requests))
    if a.report == "-" and not a.json:
        print(summary.report_content, end="")
        return
    if a.report and a.report != "-":
        Path(a.report).write_text(summary.report_content or "")
        print(f"Report written to {a.report}", file=sys.stderr)
    print(summary.model_dump_json(indent=2) if a.json else to_markdown(summary))


if __name__ == "__main__":
    main()
