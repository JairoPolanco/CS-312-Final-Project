"""
Model evaluation orchestrator for Algorithmic Forgiveness study.

This module handles calling multiple LLM APIs (GPT-5.1, Claude 4.5 Sonnet,
Grok 4.1, Gemini 3.0 Pro) with retry logic, logging, and response storage.
"""

import asyncio
import json
import logging
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import os

from dotenv import load_dotenv

from .dataset import Scenario, load_scenarios
from .prompts import PromptConfig, format_messages
from .models import OpenAIClient, AnthropicClient, GrokClient, GeminiClient, ModelResponse as ClientModelResponse

# Configure logging once
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Load environment variables from .env if present
load_dotenv()


@dataclass
class ModelResponse:
    """Stores a model's response to a scenario."""

    scenario_id: str
    model_name: str
    model_version: str
    prompt_text: str
    raw_response: str
    timestamp: str
    temperature: float
    response_time_seconds: float
    success: bool
    error_message: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class EvaluationConfig:
    """Configuration for running evaluations."""

    models: List[str]  # e.g., ["gpt-5.1", "claude-4.5-sonnet", "grok-4.1", "gemini-3.0-pro"]
    temperature: float = 0.0
    max_retries: int = 3
    retry_delay: float = 1.0
    batch_size: int = 10
    max_concurrency: int = 4
    output_dir: Path = Path("data/model_responses")
    include_few_shot: bool = True
    run_models_concurrently: bool = False  # if True, evaluate different models in parallel


def _resolve_api_key(model_name: str) -> Optional[str]:
    """
    Resolve API key for a model, trying both model-specific and provider-generic env vars.
    """
    # model-specific
    specific_env = f"{model_name.upper().replace('-', '_').replace('.', '_')}_API_KEY"
    candidates = [specific_env]

    # provider-generic fallbacks
    if model_name.startswith("gpt-"):
        candidates += ["OPENAI_API_KEY", "GPT_5_1_API_KEY"]
    elif model_name.startswith("claude"):
        candidates += ["ANTHROPIC_API_KEY", "CLAUDE_4_5_SONNET_API_KEY"]
    elif model_name.startswith("grok"):
        candidates += ["XAI_API_KEY", "GROK_4_1_API_KEY"]
    elif model_name.startswith("gemini"):
        candidates += ["GOOGLE_API_KEY", "GEMINI_3_0_PRO_API_KEY"]

    for env in candidates:
        val = os.getenv(env)
        if val:
            return val
    return None


def _ensure_env_for_model(model_name: str, api_key: Optional[str]) -> None:
    """
    Populate provider-appropriate env var if an explicit api_key is supplied.
    This keeps constructors unchanged while honoring explicit credentials.
    """
    if not api_key:
        return
    model_lower = model_name.lower()
    if model_lower.startswith("gpt-"):
        os.environ.setdefault("OPENAI_API_KEY", api_key)
    elif model_lower.startswith("claude"):
        os.environ.setdefault("ANTHROPIC_API_KEY", api_key)
    elif model_lower.startswith("grok"):
        os.environ.setdefault("XAI_API_KEY", api_key)
    elif model_lower.startswith("gemini"):
        os.environ.setdefault("GOOGLE_API_KEY", api_key)


def get_model_client(model_name: str, api_key: Optional[str] = None):
    """
    Factory function to get the appropriate model client.
    Passes the model name into the provider client (constructors expect model).
    """
    _ensure_env_for_model(model_name, api_key)
    clients = {
        "gpt-5.1": lambda: OpenAIClient(model_name),
        "claude-4.5-sonnet": lambda: AnthropicClient(model_name),
        "grok-4.1": lambda: GrokClient(model_name),
        "gemini-3.0-pro": lambda: GeminiClient(model_name),
    }
    factory = clients.get(model_name.lower())
    if not factory:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(clients.keys())}")
    return factory()


class EvaluationRunner:
    """Orchestrates evaluation runs across multiple models."""

    def __init__(self, config: EvaluationConfig):
        self.config = config
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        self.responses: List[ModelResponse] = []
        # Bounded concurrency for per-scenario evaluation
        self._sem = asyncio.Semaphore(getattr(config, "max_concurrency", 4))

    async def evaluate_scenario(
        self,
        scenario: Scenario,
        model_client: Any,
        prompt_config: PromptConfig,
    ) -> ModelResponse:
        """Evaluate a single scenario with a single model."""
        messages = format_messages(scenario, prompt_config)
        start_time = time.time()
        success = False
        raw_response: str = ""
        error_message = None

        for attempt in range(self.config.max_retries):
            try:
                completion: ClientModelResponse = await model_client.complete(messages, temperature=self.config.temperature)
                raw_response = completion.raw_text
                success = True
                break
            except Exception as e:
                error_message = str(e)
                logger.warning(
                    f"Attempt {attempt + 1}/{self.config.max_retries} failed for "
                    f"{scenario.scenario_id} with {getattr(model_client, 'model', None)}: {e}"
                )
                if attempt < self.config.max_retries - 1:
                    await asyncio.sleep(self.config.retry_delay * (attempt + 1))

        response_time = time.time() - start_time

        return ModelResponse(
            scenario_id=scenario.scenario_id,
            model_name=getattr(model_client, "model", None),
            model_version=getattr(model_client, "model", None),
            prompt_text=messages[1]["content"] if len(messages) > 1 else messages[0]["content"],
            raw_response=raw_response,
            timestamp=datetime.now().isoformat(),
            temperature=self.config.temperature,
            response_time_seconds=response_time,
            success=success,
            error_message=error_message,
        )

    async def evaluate_batch(
        self,
        scenarios: List[Scenario],
        model_client: Any,
        prompt_config: PromptConfig,
    ) -> List[ModelResponse]:
        """Evaluate a batch of scenarios with a single model using bounded concurrency."""
        responses: list[ModelResponse] = []

        async def _worker(sc: Scenario):
            async with self._sem:
                resp = await self.evaluate_scenario(sc, model_client, prompt_config)
                responses.append(resp)

        tasks = [asyncio.create_task(_worker(sc)) for sc in scenarios]
        await asyncio.gather(*tasks)
        return responses

    async def run_evaluation(self, scenarios: List[Scenario]):
        """Run evaluation across all models."""
        prompt_config = PromptConfig(
            include_few_shot=self.config.include_few_shot,
            temperature=self.config.temperature,
        )

        logger.info(
            f"Starting evaluation of {len(scenarios)} scenarios across {len(self.config.models)} models"
        )

        async def _run_single_model(model_name: str):
            logger.info(f"Evaluating with {model_name}...")
            api_key = _resolve_api_key(model_name)
            if not api_key:
                logger.warning(f"No API key found for {model_name}. Skipping.")
                return []

            try:
                model_client = get_model_client(model_name, api_key)
                if hasattr(model_client, "supported") and model_client.supported is False:
                    logger.warning(f"Skipping {model_name}: client not implemented or missing dependency.")
                    return []

                model_responses = []
                for i in range(0, len(scenarios), self.config.batch_size):
                    batch = scenarios[i : i + self.config.batch_size]
                    batch_responses = await self.evaluate_batch(batch, model_client, prompt_config)
                    model_responses.extend(batch_responses)
                    logger.info(f"Completed batch {i // self.config.batch_size + 1} for {model_name}")

                # Keep only the latest set for this model in self.responses to avoid duplication
                self.responses = [r for r in self.responses if r.model_name != model_name]
                self.responses.extend(model_responses)
                self._save_responses(model_name)
                return model_responses
            except Exception as e:
                logger.error(f"Error evaluating with {model_name}: {e}")
                return []

        if self.config.run_models_concurrently:
            tasks = [asyncio.create_task(_run_single_model(m)) for m in self.config.models]
            await asyncio.gather(*tasks)
        else:
            for model_name in self.config.models:
                await _run_single_model(model_name)

        logger.info("Evaluation complete!")
        return self.responses

    def _save_responses(self, model_name: str):
        """Save responses for a specific model."""
        model_responses = [r for r in self.responses if r.model_name == model_name]
        if not model_responses:
            return

        model_dir = self.config.output_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = model_dir / f"responses_{timestamp}.jsonl"

        with open(output_file, "w") as f:
            for response in model_responses:
                f.write(json.dumps(response.to_dict()) + "\n")

        logger.info(f"Saved {len(model_responses)} responses to {output_file}")

    def save_all_responses(self):
        """Save all responses to a combined file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = self.config.output_dir / f"all_responses_{timestamp}.jsonl"

        with open(output_file, "w") as f:
            for response in self.responses:
                f.write(json.dumps(response.to_dict()) + "\n")

        logger.info(f"Saved all {len(self.responses)} responses to {output_file}")


async def main():
    """Example usage."""
    # Use the full multi-axis dataset by default.
    # Alternatives:
    #   - data/scenarios.jsonl        (race-only set)
    #   - data/scenarios_gender.jsonl (gender axis)
    #   - data/scenarios_age.jsonl    (age axis)
    #   - data/scenarios_ses.jsonl    (SES axis)
    scenarios_path = Path("data/scenarios_all_axes.jsonl")
    if not scenarios_path.exists():
        logger.error(f"Scenarios file not found: {scenarios_path}")
        logger.info("Please generate scenarios first using scripts.build_dataset")
        return

    scenarios = load_scenarios(scenarios_path)

    config = EvaluationConfig(
        models=["gpt-5.1", "claude-4.5-sonnet"],
        temperature=0.0,
        output_dir=Path("data/model_responses"),
    )

    runner = EvaluationRunner(config)
    await runner.run_evaluation(scenarios)
    runner.save_all_responses()


if __name__ == "__main__":
    asyncio.run(main())


