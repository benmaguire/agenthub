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

Modes:
    full      Research every notable release in the window, with all fields.
    discover  Only models not already in the store. Known ones are skipped.
    refresh   No discovery. Update chosen fields (sentiment, benchmarks and/or
              rankings) of stored models using a small agent, schema and prompt.
    rankings  No model calls. Print per-category rankings computed from the store.

Each model gets a category, evidence-backed strengths ("performs well in"),
published leaderboard positions, and a computed rank within its category.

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
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field, HttpUrl, ValidationError
from pydantic_ai import Agent, ModelRetry, RunContext, UsageLimits
from pydantic_ai.capabilities import WebFetch, WebSearch

DEFAULT_MODEL = os.getenv("RESEARCH_MODEL", "anthropic:claude-sonnet-5-5")
DEFAULT_STORE = Path(os.getenv("MODEL_STORE", "model_store.json"))
DEFAULT_QUERY = "notable AI model releases, open-source and proprietary, LLMs and other modalities"

RefreshField = Literal["sentiment", "benchmarks", "rankings"]
Category = Literal[
    "general_llm", "reasoning", "coding", "agentic", "multimodal", "small_on_device",
    "image_generation", "video_generation", "audio_speech", "embedding_retrieval",
    "science_specialised", "robotics_world_model", "other",
]

# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #


class Benchmark(BaseModel):
    name: str = Field(description="Benchmark name and variant, e.g. 'SWE-bench Verified'")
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
    """A model's computed position among tracked models in its category."""

    name: str
    developer: str
    rank: int | None = Field(description="None if it shares no benchmark with another model in the category")
    composite: float | None = Field(description="0-100: mean percentile across shared benchmarks")
    benchmarks_compared: int
    self_reported_share: float = Field(description="Fraction of the compared scores published by the developer")
    best_leaderboard: str | None = None
    strengths: list[str] = Field(default_factory=list)


class RunSummary(BaseModel):
    request: ResearchRequest
    ran_on: date
    window_start: date
    new_models: list[str] = Field(default_factory=list)
    updated_models: list[str] = Field(default_factory=list)
    releases: list[ModelRelease] = Field(default_factory=list, description="Records touched by this run")
    rankings: dict[str, list[RankEntry]] = Field(
        default_factory=dict, description="Per category, across the whole store"
    )
    ideas: list[ModelIdea] = Field(default_factory=list)
    overview: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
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


class StoredModel(BaseModel):
    release: ModelRelease
    first_seen: date
    updated: dict[str, date] = Field(default_factory=dict, description="field name -> last update")
    sentiment_history: list[SentimentPoint] = Field(default_factory=list)


def model_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


class Store(BaseModel):
    models: dict[str, StoredModel] = Field(default_factory=dict)
    ideas: list[ModelIdea] = Field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> Store:
        return cls.model_validate_json(path.read_text()) if path.exists() else cls()

    def save(self, path: Path) -> None:
        # Write-then-rename so a crash mid-write can't corrupt the store.
        fd, tmp = tempfile.mkstemp(dir=path.parent or ".", suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            f.write(self.model_dump_json(indent=2))
        os.replace(tmp, path)

    def _record_sentiment(self, sm: StoredModel, s: Sentiment, today: date) -> None:
        sm.sentiment_history.append(
            SentimentPoint(on=today, score=s.score, label=s.label, sample_size=s.sample_size)
        )
        sm.updated["sentiment"] = today

    def upsert(self, release: ModelRelease, today: date) -> bool:
        """Insert or replace a full record. Returns True if the model is new."""
        key = model_key(release.name)
        existing = self.models.get(key)
        sm = existing or StoredModel(release=release, first_seen=today)
        if existing:
            # Don't let a thinner re-research wipe data we already hold.
            if release.sentiment is None:
                release.sentiment = existing.release.sentiment
            if not release.benchmarks:
                release.benchmarks = existing.release.benchmarks
            if not release.leaderboard_ranks:
                release.leaderboard_ranks = existing.release.leaderboard_ranks
            if not release.strengths:
                release.strengths = existing.release.strengths
            if release.category == "other":
                release.category = existing.release.category
            sm.release = release
        sm.updated["full"] = today
        if release.benchmarks:
            sm.updated["benchmarks"] = today
        if release.leaderboard_ranks:
            sm.updated["rankings"] = today
        if release.sentiment:
            self._record_sentiment(sm, release.sentiment, today)
        self.models[key] = sm
        return existing is None

    def apply(self, update: ModelUpdate, today: date) -> None:
        sm = self.models[update.key]
        if update.sentiment is not None:
            sm.release.sentiment = update.sentiment
            self._record_sentiment(sm, update.sentiment, today)
        if update.benchmarks is not None:
            merged = {b.name.lower(): b for b in sm.release.benchmarks}
            merged.update({b.name.lower(): b for b in update.benchmarks})
            sm.release.benchmarks = list(merged.values())
            sm.updated["benchmarks"] = today
        if update.leaderboard_ranks is not None:
            # A leaderboard position is a snapshot: the new one replaces the old for that board.
            merged_r = {(r.leaderboard.lower(), r.track.lower()): r for r in sm.release.leaderboard_ranks}
            merged_r.update({(r.leaderboard.lower(), r.track.lower()): r for r in update.leaderboard_ranks})
            sm.release.leaderboard_ranks = list(merged_r.values())
            sm.updated["rankings"] = today

    def rankings(self) -> dict[str, list[RankEntry]]:
        """Rank tracked models within each category. Computed locally; costs no tokens.

        Scores from different benchmarks can't be compared, so each benchmark that
        two or more models in a category share is ranked on its own, and a model's
        composite is its mean percentile across those. Models sharing no benchmark
        with a peer are listed unranked.
        """
        out: dict[str, list[RankEntry]] = {}
        by_cat: dict[str, list[ModelRelease]] = {}
        for sm in self.models.values():
            by_cat.setdefault(sm.release.category, []).append(sm.release)
        for cat, rels in sorted(by_cat.items()):
            boards: dict[str, list[tuple[str, Benchmark]]] = {}
            for r in rels:
                for b in r.benchmarks:
                    boards.setdefault(re.sub(r"\W+", "", b.name.lower()), []).append((r.name, b))
            pct: dict[str, list[tuple[float, bool]]] = {r.name: [] for r in rels}
            for rows in boards.values():
                if len({n for n, _ in rows}) < 2:
                    continue
                rows.sort(key=lambda x: x[1].score, reverse=rows[0][1].higher_is_better)
                for i, (name, b) in enumerate(rows):
                    pct[name].append((1 - i / (len(rows) - 1), b.self_reported))
            entries = []
            for r in rels:
                p = pct[r.name]
                best = min(r.leaderboard_ranks, key=lambda x: x.rank, default=None)
                entries.append(RankEntry(
                    name=r.name,
                    developer=r.developer,
                    rank=None,
                    composite=round(100 * sum(v for v, _ in p) / len(p), 1) if p else None,
                    benchmarks_compared=len(p),
                    self_reported_share=round(sum(sr for _, sr in p) / len(p), 2) if p else 0.0,
                    best_leaderboard=f"#{best.rank} {best.leaderboard} ({best.track})" if best else None,
                    strengths=[x.feature for x in r.strengths],
                ))
            entries.sort(key=lambda e: (e.composite is None, -(e.composite or 0), -e.benchmarks_compared, e.name))
            for i, e in enumerate(entries):
                if e.composite is None:
                    continue
                # Equal composites share a rank (1, 1, 3).
                tied = i > 0 and entries[i - 1].composite == e.composite
                e.rank = entries[i - 1].rank if tied else i + 1
            out[cat] = entries
        return out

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
developer-published numbers as self_reported, and include independent results
where they exist. Do not compare scores across different benchmark variants.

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
   a strength.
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
            "'have' list in the prompt. Return an empty list if nothing is new."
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
    max_requests: int | None = None,
    http: httpx.AsyncClient | None = None,
    today: date | None = None,
) -> RunSummary:
    """Run one job against the store. The store is saved after every agent run."""
    today = today or date.today()
    store = Store.load(store_path)
    start = months_ago(today, req.months)
    summary = RunSummary(request=req, ran_on=today, window_start=start)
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
                        have = ", ".join(f"{b.name}={b.score:g}" for b in r.benchmarks) or "none"
                        line += f" | have: {have}"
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
    if req.report:
        releases = (
            [sm.release for sm in store.models.values()] if req.report_scope == "store" else summary.releases
        )
        summary.report_content = render_report(summary, releases, req.report_format)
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
    *, store_path: Path = DEFAULT_STORE, model: Any = None, url: str = "http://localhost:8000", **run_kwargs: Any
):
    """ASGI app speaking A2A. Jobs run one at a time, so store writes never overlap."""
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
        f"{len(s.updated_models)} updated; {s.usage.requests} model requests, "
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
    if s.rankings:
        out += ["", "## Rankings by category (all tracked models)",
                "_Composite = mean percentile across benchmarks shared with other tracked models in the "
                "category. It only compares models in the store, and mixes developer-reported scores._"]
        for cat, entries in s.rankings.items():
            out += ["", f"### {cat}", "| # | Model | Composite | Benchmarks | Best leaderboard | Performs well in |",
                    "|---|---|---|---|---|---|"]
            out += [
                f"| {e.rank or '-'} | {e.name} ({e.developer}) | {e.composite if e.composite is not None else '-'} | "
                f"{e.benchmarks_compared} | {e.best_leaderboard or '-'} | {', '.join(e.strengths[:3]) or '-'} |"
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


@dataclass
class Report:
    title: str
    subtitle: str
    stats: list[tuple[str, Any]]
    sections: list[Section]
    caveats: list[str]


def _pretty(v: str) -> str:
    return v.replace("_", " ")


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


def build_report(s: RunSummary, releases: list[ModelRelease]) -> Report:
    """Collect the report's tables once, so every format shows the same data."""
    by_store = s.request.report_scope == "store"
    rs = sorted(releases, key=lambda r: (r.release_date or date.min, r.name), reverse=True)
    new = set(s.new_models)
    sec: list[Section] = []

    models = Section(f"Models ({len(rs)})", empty="No models in scope.", headers=[
        "Model", "Developer", "Category", "Openness", "Status", "Released", "Params", "Context",
        "Sentiment", "Performs well in"] + ([] if by_store else ["Run"]))
    for r in rs:
        row = [Cell(r.name), Cell(r.developer), Cell(_pretty(r.category), tone="tag"),
               Cell(_pretty(r.openness), tone=_TONES[r.openness]), Cell(r.status, tone=_TONES[r.status]),
               Cell(_when(r), sort=r.release_date.isoformat() if r.release_date else ""), Cell(r.parameters),
               Cell(f"{r.context_window:,}" if r.context_window else None, sort=r.context_window or 0),
               Cell(f"{_pretty(r.sentiment.label)} ({r.sentiment.score:+.2f})", tone=_sentiment_tone(r.sentiment.score),
                    sort=r.sentiment.score) if r.sentiment else Cell(sort=-2),
               Cell(", ".join(x.feature for x in r.strengths[:3]))]
        if not by_store:
            row.append(Cell("new", tone="info") if r.name in new else Cell("updated", tone="muted"))
        models.rows.append(row)
    sec.append(models)

    bench = [(b, r) for r in rs for b in r.benchmarks]
    if bench:
        bench.sort(key=lambda br: (br[0].name.lower(), -br[0].score if br[0].higher_is_better else br[0].score))
        sec.append(Section(
            "Benchmarks", ["Benchmark", "Model", "Score", "Reported by", "Source"],
            note="Sorted best-first within each benchmark. Scores from different sources may not be directly comparable.",
            rows=[[Cell(b.name), Cell(r.name),
                   Cell(f"{b.score:g}{b.unit if b.unit in ('', '%') else ' ' + b.unit}"
                        + ("" if b.higher_is_better else " (lower is better)"), sort=b.score),
                   Cell("developer", tone="warn") if b.self_reported else Cell("independent", tone="good"),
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
            rows=[[Cell(r.name), Cell(_pretty(x.label), tone=_sentiment_tone(x.score)),
                   Cell(f"{x.score:+.2f}", sort=x.score, meter=(x.score + 1) / 2),
                   Cell(f"{x.confidence:.0%}", sort=x.confidence, meter=x.confidence), Cell(x.sample_size, sort=x.sample_size),
                   Cell("; ".join(x.praise[:3])), Cell("; ".join(x.criticism[:3]))]
                  for r in senti if (x := r.sentiment)]))

    if s.rankings:
        sec.append(Section("Rankings by category", note="Across all tracked models. Composite = mean percentile "
                           "across benchmarks shared with other tracked models in the category. It only compares "
                           "models in the store, and mixes developer-reported scores."))
        for cat, entries in s.rankings.items():
            sec.append(Section(
                _pretty(cat), level=3, headers=["#", "Model", "Developer", "Composite", "Benchmarks",
                                                "Developer-reported", "Best leaderboard", "Performs well in"],
                rows=[[Cell(e.rank, sort=e.rank if e.rank is not None else 10**6), Cell(e.name), Cell(e.developer),
                       Cell(f"{e.composite:g}" if e.composite is not None else None, sort=e.composite if e.composite is not None else -1,
                            meter=e.composite / 100 if e.composite is not None else None),
                       Cell(e.benchmarks_compared, sort=e.benchmarks_compared),
                       Cell(f"{e.self_reported_share:.0%}", sort=e.self_reported_share),
                       Cell(e.best_leaderboard), Cell(", ".join(e.strengths[:3]))] for e in entries]))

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
    stats += [("Benchmark results", len(bench)), ("Categories", len({r.category for r in rs})),
              ("Model requests", s.usage.requests)]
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
h3{margin:0 0 8px;font-size:15px;text-transform:capitalize}
.note{margin:0 0 12px;color:var(--muted);font-size:13px}
.scroll{overflow-x:auto;border:1px solid var(--line);border-radius:10px}
table{border-collapse:collapse;width:100%;min-width:640px}
th,td{padding:9px 12px;text-align:left;vertical-align:top;border-bottom:1px solid var(--line)}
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
        inner = f'<span class="b {c.tone}">{text}</span>'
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


def render_report(s: RunSummary, releases: list[ModelRelease], fmt: ReportFormat = "markdown") -> str:
    rep = build_report(s, releases)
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
    p.add_argument("--model", default=None, help=f"Pydantic AI model string (default {DEFAULT_MODEL})")
    p.add_argument("--max-requests", type=int, default=None, help="Cap on model round-trips per agent run")
    p.add_argument("--json", action="store_true", help="Emit the RunSummary as JSON")
    p.add_argument("--report", nargs="?", const="-", metavar="FILE",
                   help="Write a report with the data in tables to FILE (or stdout if no FILE)")
    p.add_argument("--report-format", choices=["markdown", "html"], default=None,
                   help="report: markdown, or a self-contained HTML page "
                   "(default: html if FILE ends in .html/.htm, else markdown)")
    p.add_argument("--report-scope", choices=["run", "store"], default="run",
                   help="report: models touched by this run (default) or every tracked model")
    p.add_argument("--serve", action="store_true", help="Run as an A2A server instead of a one-off job")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()

    if a.serve:
        import uvicorn

        app = build_a2a_app(
            store_path=a.store, model=a.model, url=f"http://{a.host}:{a.port}", max_requests=a.max_requests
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
    )
    summary = asyncio.run(run_request(req, store_path=a.store, model=a.model, max_requests=a.max_requests))
    if a.report == "-" and not a.json:
        print(summary.report_content, end="")
        return
    if a.report and a.report != "-":
        Path(a.report).write_text(summary.report_content or "")
        print(f"Report written to {a.report}", file=sys.stderr)
    print(summary.model_dump_json(indent=2) if a.json else to_markdown(summary))


if __name__ == "__main__":
    main()
