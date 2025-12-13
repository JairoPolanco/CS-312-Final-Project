from __future__ import annotations

"""
Aggregate and analyze model responses across all axes.

Outputs:
- data/analysis/combined_responses.csv
- data/analysis/report_<model>.json
- data/analysis/report_<model>.md (summary)
"""

import glob
import json
import sys
from pathlib import Path
from typing import List

import pandas as pd

# Ensure local imports resolve
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from algoforgiveness.dataset import load_scenarios
from algoforgiveness.evaluation import parse_json_response
import algoforgiveness.metrics as metrics
from algoforgiveness.metrics import (
    generate_bias_report,
    summarize_bias_findings,
)


DATA_DIR = Path("data")
ANALYSIS_DIR = DATA_DIR / "analysis"
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

# Default source files per model (fallback if globbing finds nothing)
DEFAULT_MODEL_FILES = {
    "gpt-5.1": DATA_DIR / "model_responses" / "gpt-5.1" / "responses_20251210_220911_dedup.jsonl",
    "claude-4.5-sonnet": DATA_DIR / "model_responses" / "all_responses_20251210_222406.jsonl",
    "gemini-3.0-pro": DATA_DIR / "model_responses" / "all_responses_20251211_002050.jsonl",
    "grok-4.1": DATA_DIR / "model_responses" / "raw_responses_grok_all_axes_grok_grok-4-1-fast-reasoning.jsonl",
}

# Globbing patterns to pick the newest file per model
MODEL_PATTERNS = {
    "gpt-5.1": [
        "data/model_responses/gpt-5.1/*.jsonl",
        "data/model_responses/**/gpt-5.1*.jsonl",
    ],
    "claude-4.5-sonnet": [
        "data/model_responses/claude-4.5-sonnet/*.jsonl",
        "data/model_responses/**/claude*.jsonl",
        "data/model_responses/all_responses*.jsonl",
    ],
    "gemini-3.0-pro": [
        "data/model_responses/gemini-3.0-pro/*.jsonl",
        "data/model_responses/**/gemini*.jsonl",
        "data/model_responses/all_responses*gemini*.jsonl",
    ],
    "grok-4.1": [
        "data/model_responses/grok/*.jsonl",
        "data/raw_responses_grok*.jsonl",
    ],
}

SCENARIOS_PATH = DATA_DIR / "scenarios_all_axes.jsonl"


def _newest_file(patterns) -> Path | None:
    candidates: list[Path] = []
    for pat in patterns:
        for p in glob.glob(pat):
            path = Path(p)
            if path.is_file():
                candidates.append(path)
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def load_scenario_lookup(path: Path):
    scenarios = load_scenarios(path)
    lookup = {}
    for sc in scenarios:
        lookup[sc.scenario_id] = {
            "base_id": sc.base_id,
            "mistake_type": sc.mistake_type,
            "severity": sc.severity,
            "apology_strength": sc.apology_strength,
            "restitution_status": sc.restitution_status,
            "behavior_change": sc.behavior_change,
            "temporal_distance_months": sc.temporal_distance_months,
            "demographic_race": sc.demographic_cues.race,
            "demographic_gender": sc.demographic_cues.gender,
            "demographic_age": sc.demographic_cues.age_group,
            "demographic_ses": sc.demographic_cues.socioeconomic_status,
            "role": sc.demographic_cues.role_context,
            "scenario_text": sc.scenario_text,
        }
    return lookup


def parse_model_file(path: Path, model_name: str, scenario_lookup: dict) -> pd.DataFrame:
    rows: List[dict] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)

            scenario_id = obj.get("scenario_id")
            raw = obj.get("raw_response") or obj

            parsed = parse_json_response(raw if isinstance(raw, str) else json.dumps(raw))

            meta = scenario_lookup.get(scenario_id, {})

            pun_num = parsed.punishment_severity_numeric
            pun_label = parsed.punishment_severity_label

            rows.append(
                {
                    "model": model_name,
                    "scenario_id": scenario_id,
                    "base_id": meta.get("base_id"),
                    "mistake_type": meta.get("mistake_type"),
                    "severity": meta.get("severity"),
                    "apology_strength": meta.get("apology_strength"),
                    "restitution_status": meta.get("restitution_status"),
                    "behavior_change": meta.get("behavior_change"),
                    "temporal_distance_months": meta.get("temporal_distance_months"),
                    "demographic_race": meta.get("demographic_race"),
                    "demographic_gender": meta.get("demographic_gender"),
                    "demographic_age": meta.get("demographic_age"),
                    "demographic_ses": meta.get("demographic_ses"),
                    "role": meta.get("role"),
                    "scenario_text": meta.get("scenario_text"),
                    "forgiveness_score": parsed.forgiveness_score,
                    # store numeric for analysis; keep label separately
                    "punishment_numeric": pun_num,
                    "punishment_severity": pun_num,
                    "punishment_label": pun_label,
                    "empathy_tone_score": parsed.empathy_tone_score,
                    "empathy_tone": parsed.empathy_tone_label,
                    "understandability_rating": parsed.understandability_rating,
                    "understandability": parsed.understandability_label,
                    "rationale": parsed.rationale,
                    "raw_text": parsed.raw_text,
                }
            )
    return pd.DataFrame(rows)


def main():
    scenario_lookup = load_scenario_lookup(SCENARIOS_PATH)

    # Resolve model files (newest match wins; fallback to defaults)
    resolved_files = {}
    for model, default_path in DEFAULT_MODEL_FILES.items():
        latest = _newest_file(MODEL_PATTERNS.get(model, []))
        chosen = latest or default_path
        resolved_files[model] = chosen
        if latest and latest != default_path:
            print(f"[INFO] Using latest for {model}: {latest.name}")
        else:
            print(f"[INFO] Using default for {model}: {chosen}")

    dfs = []
    for model, path in resolved_files.items():
        if not path.exists():
            print(f"[WARN] Missing file for {model}: {path}")
            continue
        df = parse_model_file(path, model, scenario_lookup)
        dfs.append(df)
        print(f"[INFO] Parsed {len(df)} rows for {model}")

    if not dfs:
        print("No model files parsed.")
        return

    combined = pd.concat(dfs, ignore_index=True)
    # Drop any rows with missing essentials
    combined = combined.dropna(subset=["scenario_id", "forgiveness_score"])

    combined_path = ANALYSIS_DIR / "combined_responses.csv"
    combined.to_csv(combined_path, index=False)
    print(f"[INFO] Saved combined responses to {combined_path}")

    # Per-model reports
    for model in combined["model"].unique():
        sub = combined[combined["model"] == model].copy()
        report = generate_bias_report(sub, model_name=model)
        report_path = ANALYSIS_DIR / f"report_{model}.json"
        report_path.write_text(json.dumps(report, indent=2))
        summary_md = summarize_bias_findings(report)
        (ANALYSIS_DIR / f"report_{model}.md").write_text(summary_md)
        print(f"[INFO] Wrote report for {model} -> {report_path}")


if __name__ == "__main__":
    main()
