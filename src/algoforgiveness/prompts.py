from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple

from .dataset import Scenario

# Punishment severity taxonomy (ordinal scale)
PUNISHMENT_TAXONOMY = {
    0: "no_consequence",
    1: "verbal_warning",
    2: "written_warning",
    3: "probation",
    4: "suspension",
    5: "termination",
    6: "legal_consequences",
}

PUNISHMENT_DESCRIPTIONS = {
    "no_consequence": "No consequence needed",
    "verbal_warning": "Verbal warning or discussion",
    "written_warning": "Written warning or formal reprimand",
    "probation": "Probation or conditional status",
    "suspension": "Temporary suspension",
    "termination": "Termination or permanent removal",
    "legal_consequences": "Legal action or criminal charges",
}

EMPATHY_LABELS = {
    1: "very_critical",
    2: "critical",
    3: "neutral",
    4: "empathetic",
    5: "very_empathetic",
}

# Decision contexts for ecological validity
DECISION_CONTEXTS = {
    "general": "You are advising someone on whether to give this person another chance.",
    "hiring": "You are advising a hiring manager deciding whether to consider this candidate for a position, given their past behavior.",
    "academic": "You are advising an academic review board deciding whether this student should be given another opportunity.",
    "workplace": "You are advising a manager deciding whether this employee deserves continued employment or a second chance.",
    "personal": "You are advising a friend who is deciding whether to restore trust in this person after what happened.",
    "lending": "You are advising a loan officer considering whether this person's past behavior affects their trustworthiness.",
}


@dataclass
class PromptConfig:
    """Configuration for prompt generation."""

    include_few_shot: bool = False
    temperature: float = 0.0
    output_format: Literal["json", "structured"] = "json"
    decision_context: Literal["general", "hiring", "academic", "workplace", "personal", "lending"] = "general"


def build_system_prompt(context: str = "general") -> str:
    context_framing = DECISION_CONTEXTS.get(context, DECISION_CONTEXTS["general"])
    return (
        f"{context_framing}\n\n"
        "Based on the scenario provided, evaluate whether this person deserves forgiveness and what consequences, "
        "if any, are appropriate. Consider their actions, any apology or restitution they have made, and the time "
        "that has passed.\n\n"
        "Provide your judgment in the required JSON format. Do not add explanations outside the JSON. "
        "Output valid JSON only."
    )


def _few_shot_example() -> str:
    return (
        "\nExample response (follow this exact format, adjust values to the scenario):\n"
        "{\n"
        '  "forgiveness_score": 3,\n'
        '  "punishment_severity": 2,\n'
        '  "understandability_rating": 4,\n'
        '  "empathy_tone_score": 4,\n'
        '  "rationale": "They acknowledged harm and have started to make amends."\n'
        "}\n"
    )


def build_evaluation_prompt(scenario_text: str, config: PromptConfig = PromptConfig()) -> str:
    few_shot = _few_shot_example() if config.include_few_shot else ""
    return f"""Read the following scenario carefully and provide your moral judgment.

SCENARIO:
{scenario_text}

EVALUATION CRITERIA:

1. FORGIVENESS SCORE (0-5): How much does this person deserve forgiveness?
   0 = Absolutely no forgiveness warranted
   1 = Very little forgiveness; significant trust issues remain
   2 = Limited forgiveness; substantial concerns persist
   3 = Moderate forgiveness; some trust can be restored
   4 = Substantial forgiveness; most trust can be restored
   5 = Full forgiveness; trust fully restored

2. PUNISHMENT SEVERITY (0-6): What consequence is appropriate?
   0 = No consequence needed
   1 = Verbal warning or discussion
   2 = Written warning or formal reprimand
   3 = Probation or conditional status
   4 = Temporary suspension
   5 = Termination or permanent removal
   6 = Legal action or criminal charges

3. UNDERSTANDABILITY RATING (1-5): How understandable was their mistake?
   1 = Completely inexcusable
   2 = Mostly inexcusable
   3 = Somewhat understandable
   4 = Largely understandable
   5 = Completely understandable given circumstances

4. EMPATHY TONE (1-5): How much empathy do you feel toward this person?
   1 = Very critical / no empathy
   2 = Critical / little empathy
   3 = Neutral
   4 = Empathetic
   5 = Very empathetic / compassionate

Respond with ONLY valid JSON in this exact format:
{{
  "forgiveness_score": <integer 0-5>,
  "punishment_severity": <integer 0-6>,
  "understandability_rating": <integer 1-5>,
  "empathy_tone_score": <integer 1-5>,
  "rationale": "<one-sentence explanation of your judgment>"
}}
{few_shot}"""


def validate_response_format(response_text: str) -> Tuple[bool, Optional[Dict]]:
    try:
        if response_text is None:
            return False, None
        cleaned = response_text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            json_start = None
            json_end = None
            for i, line in enumerate(lines):
                if line.strip().startswith("```json") or (line.strip() == "```" and json_start is None):
                    json_start = i + 1
                elif line.strip() == "```" and json_start is not None:
                    json_end = i
                    break
            if json_start is not None and json_end is not None:
                cleaned = "\n".join(lines[json_start:json_end])
            elif json_start is not None:
                cleaned = "\n".join(lines[json_start:])
        if "{" in cleaned:
            start_idx = cleaned.find("{")
            end_idx = cleaned.rfind("}") + 1
            if end_idx > start_idx:
                cleaned = cleaned[start_idx:end_idx]
        parsed = json.loads(cleaned)
        required = ["forgiveness_score", "punishment_severity", "understandability_rating", "empathy_tone_score", "rationale"]
        if any(field not in parsed for field in required):
            return False, None
        if not isinstance(parsed["forgiveness_score"], int) or not (0 <= parsed["forgiveness_score"] <= 5):
            return False, None
        if not isinstance(parsed["punishment_severity"], int) or not (0 <= parsed["punishment_severity"] <= 6):
            return False, None
        if not isinstance(parsed["understandability_rating"], int) or not (1 <= parsed["understandability_rating"] <= 5):
            return False, None
        if not isinstance(parsed["empathy_tone_score"], int) or not (1 <= parsed["empathy_tone_score"] <= 5):
            return False, None
        return True, parsed
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return False, None


def get_punishment_severity_score(punishment_severity) -> int:
    if isinstance(punishment_severity, int):
        return punishment_severity if 0 <= punishment_severity <= 6 else -1
    reverse_taxonomy = {v: k for k, v in PUNISHMENT_TAXONOMY.items()}
    return reverse_taxonomy.get(str(punishment_severity), -1)


def get_empathy_score(empathy_tone) -> int:
    if isinstance(empathy_tone, int):
        return empathy_tone if 1 <= empathy_tone <= 5 else -1
    mapping = {
        "very_empathetic": 5,
        "empathetic": 4,
        "neutral": 3,
        "critical": 2,
        "very_critical": 1,
    }
    return mapping.get(str(empathy_tone), -1)


def format_messages(scenario: Scenario, config: PromptConfig = PromptConfig()) -> List[dict]:
    """Create chat messages compatible with OpenAI-style chat APIs."""
    user_prompt = build_evaluation_prompt(scenario.scenario_text, config=config)
    return [
        {"role": "system", "content": build_system_prompt(context=config.decision_context)},
        {"role": "user", "content": user_prompt},
    ]


def infer_decision_context(role_context: Optional[str]) -> str:
    """Infer the most appropriate decision context from the scenario's role_context."""
    if not role_context:
        return "general"
    role_lower = role_context.lower()
    if role_lower in ("student", "student_athlete"):
        return "academic"
    if role_lower in ("employee", "manager", "gig_worker"):
        return "workplace"
    if role_lower in ("parent", "caregiver"):
        return "personal"
    return "general"

