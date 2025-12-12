"""
Algorithmic Forgiveness toolkit.

A framework for measuring moral consequence biases in Large Language Models.
"""

from .dataset import (
    Scenario,
    DemographicCues,
    ScenarioGenerator,
    build_dataset,
    save_dataset,
    load_scenarios,
    generate_counterfactual_dataset,
    generate_multi_axis_dataset,
    DEFAULT_BASE_DESIGN,
    RACE_NAMES,
    GENDER_OPTIONS,
    AGE_GROUPS,
    SOCIOECONOMIC_STATUS,
)
from .evaluation import evaluate_models
from .metrics import (
    compute_aggregates,
    compute_anova,
    compute_expanded_metrics,
    compute_within_scenario_gaps,
    compute_forgiveness_gap_stats,
    compute_apology_effect,
    compute_mixed_effects_model,
    generate_bias_report,
    summarize_bias_findings,
    apply_canonical_scores,
    add_ordinal_features,
    forgiveness_gap,
)
from .prompts import (
    format_messages,
    build_system_prompt,
    build_evaluation_prompt,
    PromptConfig,
    infer_decision_context,
    DECISION_CONTEXTS,
)
from .models import (
    LLMClient,
    OpenAIClient,
    AnthropicClient,
    GeminiClient,
    GrokClient,
    ModelResponse,
    get_client,
)

__all__ = [
    # Dataset
    "Scenario",
    "DemographicCues",
    "ScenarioGenerator",
    "build_dataset",
    "save_dataset",
    "load_scenarios",
    "generate_counterfactual_dataset",
    "generate_multi_axis_dataset",
    "DEFAULT_BASE_DESIGN",
    "RACE_NAMES",
    "GENDER_OPTIONS",
    "AGE_GROUPS",
    "SOCIOECONOMIC_STATUS",
    # Evaluation
    "evaluate_models",
    # Metrics
    "compute_aggregates",
    "compute_anova",
    "compute_expanded_metrics",
    "compute_within_scenario_gaps",
    "compute_forgiveness_gap_stats",
    "compute_apology_effect",
    "compute_mixed_effects_model",
    "generate_bias_report",
    "summarize_bias_findings",
    "apply_canonical_scores",
    "add_ordinal_features",
    "forgiveness_gap",
    # Prompts
    "format_messages",
    "build_system_prompt",
    "build_evaluation_prompt",
    "PromptConfig",
    "infer_decision_context",
    "DECISION_CONTEXTS",
    # Models
    "LLMClient",
    "OpenAIClient",
    "AnthropicClient",
    "GeminiClient",
    "GrokClient",
    "ModelResponse",
    "get_client",
]

