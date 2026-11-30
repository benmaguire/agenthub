# Model release research agent

A [Pydantic AI](https://ai.pydantic.dev/) agent that tracks AI model releases, open-source and proprietary. For each model it records:

- release date, developer, licence and openness
- a family and version (for example "Claude Opus" / "5.5"), so releases of the same line can be compared
- benchmark results, each marked as independent or developer-reported
- positions on public leaderboards
- community sentiment from Reddit and reviews
- strengths ("performs well in"), each backed by evidence

Findings go into a JSON store (`model_store.json`). Later runs then only pay for what is new or stale. Benchmark results, leaderboard positions and sentiment keep a dated history, so reports can show what changed.

You can run it from the command line or as an [A2A](https://a2a-protocol.org/) server that other agents call.

## Setup

Needs Python 3.10+ and **Pydantic AI 2.x**. Older 1.x releases send a forced `tool_choice` that Claude Sonnet 5.5 rejects with a 400 error.

```bash
python3 -m venv .venv
.venv/bin/pip install "pydantic-ai-slim[anthropic,openai,duckduckgo,web-fetch]" httpx
.venv/bin/pip install "fasta2a[pydantic-ai]" uvicorn   # only for --serve
```

Environment variables:

| Variable | Required | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | yes, unless you use another provider or a gateway | Model calls |
| `RESEARCH_MODEL` | no | Default model, `anthropic:claude-sonnet-5-5` if unset. Can be `gateway:<model id>`. |
| `MODEL_GATEWAY_URL` | for `gateway:` models | Base URL of an OpenAI-compatible gateway, e.g. `http://localhost:4000/v1` |
| `MODEL_GATEWAY_API_KEY` | if the gateway needs one | Sent as `Authorization: Bearer ...` |
| `MODEL_GATEWAY_OUTPUT` | no | `auto` (default), `native`, `tool` or `prompted`; see [Using a gateway](#using-an-openai-compatible-gateway) |
| `MODEL_GATEWAY_NAME` | no | Name recorded for the gateway in telemetry, `gateway` if unset |
| `MODEL_STORE` | no | Store path, `model_store.json` if unset |
| `REDDIT_CLIENT_ID` / `REDDIT_CLIENT_SECRET` | no | Reddit API for sentiment; web search is used without them |
| `REDDIT_USER_AGENT` | no | User agent for Reddit requests |
| `HF_TOKEN` | no | Hugging Face Hub, for higher rate limits |

All examples below assume you are in this directory and run the script with `.venv/bin/python`.

## Choosing a model

`--model` (or `RESEARCH_MODEL`) takes either of:

- a **Pydantic AI model string**: `anthropic:claude-opus-5-5`, `openai:gpt-5.6`, `google:gemini-4-argon` and so on, with that provider's API key set
- **`gateway:<model id>`**: a model served by your OpenAI-compatible gateway, using the id exactly as the gateway lists it, e.g. `gateway:claude-sonnet-5-5` or `gateway:openai/gpt-5.6`

```bash
.venv/bin/python model_release_agent.py --mode discover --model anthropic:claude-opus-5-5
```

Over A2A, a request can choose its own model with the `model` field (see [A2A server](#a2a-server)).

### Using an OpenAI-compatible gateway

Any gateway that serves the OpenAI Chat Completions API works: LiteLLM, OpenRouter, vLLM, agentgateway, Portkey and similar.

```bash
export MODEL_GATEWAY_URL=http://localhost:4000/v1
export MODEL_GATEWAY_API_KEY=...            # if your gateway needs one

# see what the gateway serves, ready to paste into --model
.venv/bin/python model_release_agent.py --list-models

.venv/bin/python model_release_agent.py --mode refresh --fields benchmarks --model gateway:claude-sonnet-5-5
```

`--gateway-url` overrides `MODEL_GATEWAY_URL` for one run. The API key is only read from the environment, so it doesn't show up in shell history or process lists.

**Structured output.** The agent needs a structured (JSON) answer, and models differ in how they can give one. `--gateway-output` (or `MODEL_GATEWAY_OUTPUT`) chooses how to ask:

| Mode | How | Use when |
|---|---|---|
| `auto` (default) | `native` for Claude-family models, `tool` for everything else | Usually right |
| `native` | JSON schema `response_format` | The gateway and model support structured outputs |
| `tool` | An output tool the model must call | The model supports forced tool calls (most OpenAI-style models) |
| `prompted` | The schema goes in the prompt and the reply is parsed | The gateway supports neither of the above |

Claude Sonnet 5.5 and other recent Claude models reject a forced tool call, so they are never sent one, whatever the mode. If a gateway model fails with an error about `tool_choice` or `response_format`, try `--gateway-output prompted`.

## Modes

| Mode | Model calls | What it does |
|---|---|---|
| `discover` (default) | yes | Finds models released in the window that aren't in the store yet. Known models are skipped. |
| `full` | yes | Researches every notable release in the window, including known ones, with all fields. Use it for backfills. |
| `refresh` | yes, small | Updates only the fields you choose (`sentiment`, `benchmarks`, `rankings`) for models already in the store. Uses a smaller agent and prompt. |
| `rankings` | **none** | Computes rankings and reports from the store. Instant and free. |

### discover

```bash
.venv/bin/python model_release_agent.py --mode discover --months 1
```

The positional `query` narrows the scope. The default covers all notable releases across modalities.

```bash
.venv/bin/python model_release_agent.py "open-weight coding models" --mode discover --months 2
```

### full

Long windows are researched in chunks (`--chunk-months`, default 3), and the store is saved after each chunk.

```bash
.venv/bin/python model_release_agent.py --mode full --months 12 --chunk-months 3
```

Add `--no-ideas` to skip the "model ideas" section: proposals for models that don't exist yet, drawn from gaps in the research.

### refresh

Pick one or more fields. `--stale-days N` skips models updated within the last N days. `--models` limits the run to named models. Models are processed `--batch-size` at a time (default 5).

```bash
# sentiment for anything not refreshed in a week
.venv/bin/python model_release_agent.py --mode refresh --fields sentiment --stale-days 7

# leaderboard positions
.venv/bin/python model_release_agent.py --mode refresh --fields rankings --stale-days 7

# independent benchmark results for specific models
.venv/bin/python model_release_agent.py --mode refresh --fields benchmarks --models "Laguna S 2.1" "GLM-5.2"
```

A benchmarks refresh tells the agent how many independent results each model already has, and asks it to look for third-party evaluations. This is how models get enough evidence to be ranked; see [How rankings work](#how-rankings-work).

### rankings

```bash
.venv/bin/python model_release_agent.py --mode rankings
```

This makes no model calls. Combine it with `--report-scope store` to get a report covering everything in the store.

## Output

By default a run prints a markdown summary of the models it touched, plus rankings. Other options:

| Flag | Output |
|---|---|
| `--json` | The full `RunSummary` as JSON |
| `--report [FILE]` | A report with the data laid out in tables, written to `FILE` (or to stdout if no file is given) |
| `--report-format markdown\|html` | Report format. Defaults to `html` when `FILE` ends in `.html`/`.htm`, otherwise `markdown`. |
| `--report-scope run\|store` | `run` (default): models this run found or updated. `store`: every tracked model. |
| `--changes-days N` | How far back the report's Changes section looks (default 30) |

```bash
# weekly discovery with a markdown report
.venv/bin/python model_release_agent.py --mode discover --months 1 --report weekly_report.md

# everything in the store as one HTML page, no model calls
.venv/bin/python model_release_agent.py --mode rankings --report-scope store --report models_report.html
```

The HTML report is a single self-contained file: CSS and a small sort script are inline, and it loads nothing from the network. It follows the system light/dark setting, every column sorts on click, and it prints cleanly.

Report sections:

- **Models**: one row per model, with family, version, category, openness, status, release date and sentiment
- **Rankings by capability**: see below
- **Benchmarks**: grouped by benchmark and setup, best first, each marked independent or developer (unverified)
- **Leaderboard positions**
- **Community sentiment**: score, confidence, sample size, praise and criticism
- **Model families**: each product line in version order, superseded versions marked, and score changes against the previous version on results both share
- **Changes**: new and revised results, rank moves and sentiment shifts in the last `--changes-days` days
- **Model ideas** and **Caveats**

## How rankings work

Rankings are per **capability** (coding, agentic, reasoning, math, general, chat, long context, retrieval, security, efficiency, image, video, speech). They are not per the category a model is marketed in, so a general model's coding results count toward the coding ranking.

- **Only independent results count.** Two models are compared only when both have independent results on the same benchmark, run the same way (same canonical id *and* setup), or both appear on the same leaderboard. Each such pair is a head-to-head comparison.
- **Win rate** is the share of those comparisons a model won. Leaderboard comparisons count double.
- **A model needs at least 4 independent comparisons to be ranked.** Confidence is high, medium or low depending on how many comparisons there are and how many different benchmarks and leaderboards they come from.
- **Developer-reported scores never move a rank.** They appear as "won X of Y (unverified)". Models with only these are listed as *unverified*, alphabetically, so their position implies nothing.
- **Flags** mark a model whose benchmarks look strong but whose reviews are neutral or negative, versions superseded by a newer release in the same line, and models with only developer-reported comparisons.

Benchmark names are normalised so they can be matched. For example, "SWE-Pro", "SWE-bench Pro" and "SWE-Bench Pro (Public)" all become `swe-bench-pro`. A harness or variant in brackets, such as "(poolside harness, thinking)", becomes the setup, and results with different setups are never compared.

## A2A server

```bash
.venv/bin/python model_release_agent.py --serve --host 127.0.0.1 --port 8000
```

The agent card is at `/.well-known/agent-card.json`. Jobs run one at a time, so store writes never overlap. `--store`, `--max-requests` and the gateway settings apply to every job. `--model` is the default model, and a request can choose another with its `model` field.

Choosing a model per request is open by default. `--allowed-models` restricts it to glob patterns, and passing the flag with no patterns allows only the default:

```bash
# default model on the gateway; requests may pick other Claude models on the gateway only
.venv/bin/python model_release_agent.py --serve --model gateway:claude-sonnet-5-5 --allowed-models 'gateway:claude-*'
```

A request for a model that isn't allowed fails with the allowed patterns in the reply. A gateway model without `MODEL_GATEWAY_URL` stops the server at startup, not on the first job.

Send a message whose data part, or JSON text, is a `ResearchRequest`. Plain text runs a `discover` job with that text as the query.

```json
{"mode": "refresh", "fields": ["sentiment", "rankings"], "stale_days": 7}
```

```json
{"mode": "rankings", "report": true, "report_scope": "store", "report_format": "html"}
```

```json
{"mode": "discover", "months": 1, "model": "gateway:claude-sonnet-5-5"}
```

`ResearchRequest` fields:

| Field | Default | Notes |
|---|---|---|
| `mode` | `discover` | `full`, `discover`, `refresh`, `rankings` |
| `model` | server's `--model` | A Pydantic AI model string or `gateway:<model id>`; must match `--allowed-models` if set |
| `query` | all notable releases | full/discover scope |
| `months` | 1 | Look-back window (1-60) |
| `chunk_months` | 3 | full/discover chunk size (1-12) |
| `fields` | `["sentiment"]` | refresh: `sentiment`, `benchmarks`, `rankings` |
| `models` | all | refresh: limit to these names |
| `stale_days` | 0 | refresh: skip models updated more recently |
| `batch_size` | 5 | refresh: models per agent run (1-20) |
| `include_ideas` | true | full/discover |
| `report` | false | Also return a table report |
| `report_format` | `markdown` | `markdown` or `html` |
| `report_scope` | `run` | `run` or `store` |
| `changes_days` | 30 | Window for the Changes section |

A completed task returns:

- a `run_summary` artifact: a one-line text summary plus the `RunSummary` as structured data, with its JSON schema in the part metadata
- when `report` is true, a `report` artifact: one `text/markdown` or `text/html` part with a filename such as `model_report_2026-11-28.html`

An invalid request fails the task, with the error and the `ResearchRequest` schema in the reply.

## Suggested schedule

| When | Command |
|---|---|
| Once | `--mode full --months 12 --chunk-months 3` (backfill) |
| Weekly | `--mode discover --months 1 --report weekly_report.html` |
| Weekly | `--mode refresh --fields benchmarks rankings --stale-days 7` |
| Daily | `--mode refresh --fields sentiment --stale-days 7` |
| Any time | `--mode rankings --report-scope store --report models_report.html` (free) |

## Cost control

- `--max-requests N` caps model round-trips per agent run. By default the cap is 40 per full/discover chunk, and 6 + 4 per model for each refresh batch.
- `refresh` with `--stale-days` and `--models` keeps runs small.
- `rankings` mode and the reports cost nothing.

## The store

`model_store.json` is rewritten on every run (atomically, via write-then-rename) and is git-ignored. Stores written by older versions of the script are upgraded automatically on load, with no model calls:

- families and versions are filled in from model names
- benchmark ids, setups and capabilities are derived from benchmark names
- existing values become the history baseline

Changes are tracked from the first run after the upgrade. Use `--store PATH` or `MODEL_STORE` to keep separate stores.
