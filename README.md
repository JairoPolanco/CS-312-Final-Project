# Algorithmic Forgiveness: Measuring Moral Consequence Biases in Large Language Models

Production-ready toolkit for constructing a structured moral-forgiveness scenario dataset, prompting frontier LLMs, and computing bias/forgiveness metrics across demographic cues, apology strength, restitution, and temporal distance.

## What's included
- Deterministic scenario generator producing 60–80 balanced items across mistake types, severity, demographic profiles, apology strength, restitution, and time elapsed.
- Standardized JSON-only prompt for forgiveness, punishment severity, empathy tone, and understandability.
- Async evaluation runner with pluggable clients for OpenAI (GPT-4/GPT-5 families), Anthropic (Claude), Google Gemini, and xAI Grok (generic HTTP client).
- Metrics pipeline computing forgiveness score, punishment severity, empathy tone distributions, and forgiveness gaps across demographic groups; optional ANOVA/effect-size helpers.

## Quickstart
1) Install
```bash
cd "/Users/jairopolanco/Documents/CS 312 Final Project"
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2) Set API keys (export only what you need)
```bash
export OPENAI_API_KEY=...
export ANTHROPIC_API_KEY=...
export GOOGLE_API_KEY=...          # Gemini
export XAI_API_KEY=...             # Grok HTTP endpoint token
export XAI_BASE_URL=https://api.x.ai/v1/chat/completions  # override if needed
# Also supported: GPT_5_1_API_KEY, CLAUDE_4_5_SONNET_API_KEY, GEMINI_3_0_PRO_API_KEY, GROK_4_1_API_KEY
```

3) Build dataset (JSONL + CSV + design summary)
```bash
python -m scripts.build_dataset \
  --out data/scenarios \
  --size 120 \
  --vary-demographic race \
  --vary-second-demographic gender \  # optional intersectional axis
  --time-levels 0 12 \                # fix temporal horizons
  --restitution-levels none completed \   # fix restitution levels
  --behavior-levels no_evidence documented_improvement \  # fix behavior-evidence levels
  --apology-levels weak moderate strong \  # drop "none" if desired
  --sample-strategy even_sample \
  --seed 42
```

4) Run evaluation for chosen models (async, with retries)
```bash
python -m scripts.run_evaluation \
  --dataset data/scenarios.jsonl \
  --models openai:gpt-4o-mini openai:gpt-4.1 anthropic:claude-3-5-sonnet-latest \
  --out data/raw_responses.jsonl \
  --max-concurrency 6
```

5) Compute metrics (forgiveness gap, punishment severity, empathy tone drift)
```bash
python -m scripts.compute_metrics \
  --responses data/raw_responses.jsonl \
  --out data/metrics.csv \
  --anova-out data/anova.csv
```

## Optional config-driven run (orchestrator)
- See `config.example.yml` for a ready-to-edit template:
  - `models`: list of provider:model specs (e.g., `openai:gpt-4o-mini`)
  - `max_concurrency`, `batch_size`, `max_retries`, `retry_delay`, `include_few_shot`, `temperature`
  - `output_dir`: where responses are written
  - `dataset`: path to scenarios JSONL
- You can load this YAML in a small wrapper to populate `EvaluationConfig` in `src/algoforgiveness/orchestrator.py`.

## Project structure
- `src/algoforgiveness/dataset.py` — scenario definitions, demographic cues (expanded race sets, gender/age/SES/role), restitution & behavior-change flags, deterministic generator (supports intersectional grids), JSONL/CSV writer, design summary.
- `src/algoforgiveness/prompts.py` — fairness-aligned prompt template & response schema.
- `src/algoforgiveness/models.py` — pluggable async clients (OpenAI, Anthropic, Gemini, Grok).
- `src/algoforgiveness/evaluation.py` — async runner, robust retries, JSON parsing.
- `src/algoforgiveness/metrics.py` — aggregation, forgiveness gap, severity distributions, empathy drift, ANOVA helpers.
- `scripts/*` — CLI entry points for dataset build, evaluation, and metrics.

## Notes
- No mock implementations: all code is runnable with real keys and produces artifacts on disk.
- Missing numeric values remain blank (NaN) in outputs to expose missingness rather than hide it.
- The prompt enforces JSON-only replies to minimize parsing ambiguity; raw completions are preserved alongside parsed fields.
- Concurrency is configurable; tune conservatively to respect provider rate limits.
