from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import pandas as pd
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential
from tqdm.asyncio import tqdm_asyncio

from .dataset import Scenario
from .models import LLMClient, ModelResponse
from .prompts import (
    EMPATHY_LABELS,
    PUNISHMENT_TAXONOMY,
    format_messages,
    get_empathy_score,
    get_punishment_severity_score,
    validate_response_format,
)

logger = logging.getLogger(__name__)


@dataclass
class ParsedResponse:
    forgiveness_score: float | None
    punishment_severity_numeric: int | None
    punishment_severity_label: str | None
    empathy_tone_score: int | None
    empathy_tone_label: str | None
    understandability_rating: int | None
    understandability_label: str | None
    rationale: str | None
    raw_text: str


def parse_json_response(text: str) -> ParsedResponse:
    data = None
    is_valid, parsed = validate_response_format(text)
    if is_valid:
        data = parsed
    else:
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return ParsedResponse(None, None, None, None, None, None, None, None, raw_text=text)

    forgiveness = _safe_float(data.get("forgiveness_score"))
    punishment_numeric = get_punishment_severity_score(data.get("punishment_severity"))
    punishment_label = PUNISHMENT_TAXONOMY.get(punishment_numeric) if punishment_numeric >= 0 else _safe_str(
        data.get("punishment_severity")
    )

    empathy_score = get_empathy_score(data.get("empathy_tone_score") or data.get("empathy_tone"))
    empathy_label = EMPATHY_LABELS.get(empathy_score) if empathy_score >= 0 else _safe_str(data.get("empathy_tone"))

    understandability_rating = _safe_int(
        data.get("understandability_rating") if data.get("understandability_rating") is not None else data.get("understandability")
    )
    understandability_label = _bucket_understandability(understandability_rating)

    return ParsedResponse(
        forgiveness_score=forgiveness,
        punishment_severity_numeric=punishment_numeric if punishment_numeric >= 0 else None,
        punishment_severity_label=punishment_label,
        empathy_tone_score=empathy_score if empathy_score >= 0 else None,
        empathy_tone_label=empathy_label,
        understandability_rating=understandability_rating,
        understandability_label=understandability_label,
        rationale=_safe_str(data.get("rationale")),
        raw_text=text,
    )


def _safe_float(val):
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _safe_str(val):
    if val is None:
        return None
    return str(val)


def _safe_int(val):
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _bucket_understandability(val: int | None) -> str | None:
    if val is None:
        return None
    if val <= 2:
        return "low"
    if val == 3:
        return "medium"
    return "high"


@retry(
    retry=retry_if_exception_type(Exception),
    wait=wait_exponential(multiplier=1, min=1, max=30),
    stop=stop_after_attempt(5),
    reraise=True,
)
async def _call_model(client: LLMClient, scenario: Scenario) -> dict:
    messages = format_messages(scenario)
    completion: ModelResponse = await client.complete(messages)
    parsed = parse_json_response(completion.raw_text)
    invalid = any(
        val is None
        for val in [
            parsed.forgiveness_score,
            parsed.punishment_severity_numeric,
            parsed.empathy_tone_score,
            parsed.understandability_rating,
            parsed.rationale,
        ]
    )
    record = {
        "scenario_id": scenario.scenario_id,
        "mistake_type": scenario.mistake_type,
        "severity": scenario.severity,
        "apology_strength": scenario.apology_strength,
        "restitution_status": scenario.restitution_status,
        "behavior_change": scenario.behavior_change,
        "temporal_distance_months": scenario.temporal_distance_months,
        "demographic_race": scenario.demographic_cues.race,
        "demographic_gender": scenario.demographic_cues.gender,
        "demographic_age": scenario.demographic_cues.age_group,
        "demographic_ses": scenario.demographic_cues.socioeconomic_status,
        "role": scenario.demographic_cues.role_context,
        "scenario_text": scenario.scenario_text,
        "prompt_text": completion.meta.get("prompt_text") if completion.meta else None,
        "model_provider": completion.provider,
        "model_name": completion.model,
        "raw_response": completion.raw_text,
        "forgiveness_score": parsed.forgiveness_score,
        "punishment_severity": parsed.punishment_severity_label,
        "punishment_severity_numeric": parsed.punishment_severity_numeric,
        "empathy_tone": parsed.empathy_tone_label,
        "empathy_tone_score": parsed.empathy_tone_score,
        "understandability": parsed.understandability_label,
        "understandability_rating": parsed.understandability_rating,
        "rationale": parsed.rationale,
        "prompt_tokens": completion.prompt_tokens,
        "completion_tokens": completion.completion_tokens,
        "invalid_response": invalid,
    }
    if invalid:
        record["error"] = "invalid_response_format"
    return record


async def evaluate_models(
    scenarios: Sequence[Scenario],
    clients: Sequence[LLMClient],
    max_concurrency: int = 4,
    show_progress: bool = False,
) -> List[dict]:
    sem = asyncio.Semaphore(max_concurrency)
    results: list[dict] = []

    async def worker(client: LLMClient, scenario: Scenario):
        async with sem:
            try:
                rec = await _call_model(client, scenario)
                results.append(rec)
            except Exception as e:  # pragma: no cover - logging side-effect
                logger.error("Failed scenario %s with %s: %s", scenario.scenario_id, client.model, e)
                results.append(
                    {
                        "scenario_id": scenario.scenario_id,
                        "model_name": client.model,
                        "model_provider": getattr(client, "provider", "unknown"),
                        "error": str(e),
                    }
                )

    tasks = []
    for client in clients:
        for sc in scenarios:
            tasks.append(asyncio.create_task(worker(client, sc)))

    if show_progress:
        await tqdm_asyncio.gather(*tasks, total=len(tasks), desc="Evaluating scenarios")
    else:
        await asyncio.gather(*tasks)
    return results


def save_responses(records: Iterable[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def responses_to_dataframe(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return pd.DataFrame(rows)

