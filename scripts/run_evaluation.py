import argparse
import asyncio
import logging
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from algoforgiveness.dataset import load_scenarios
from algoforgiveness.evaluation import evaluate_models, save_responses
from algoforgiveness.models import get_client

# Load environment variables from .env file
load_dotenv()

# Basic logging to surface progress in the console
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def parse_models(values):
    return [v.strip() for v in values]


def main():
    parser = argparse.ArgumentParser(description="Run Algorithmic Forgiveness evaluation.")
    parser.add_argument("--dataset", required=True, help="Path to scenario JSONL")
    parser.add_argument("--models", nargs="+", required=True, help="Model specs provider:model")
    parser.add_argument("--out", required=True, help="Output responses JSONL")
    parser.add_argument("--max-concurrency", type=int, default=4, help="Max concurrent API calls")
    parser.add_argument("--progress", action="store_true", help="Show tqdm progress for scenario/model pairs")
    args = parser.parse_args()

    scenarios = load_scenarios(Path(args.dataset))
    model_specs = parse_models(args.models)

    logging.info("Starting evaluation for %d scenarios across %d models", len(scenarios), len(model_specs))
    all_records = []

    # Normalize output root: always write under data/model_responses/<model_name>/
    # Even if a file is provided (e.g., data/raw_responses.jsonl), anchor to
    # the parent directory and append `model_responses/` to keep a consistent layout.
    out_root = Path(args.out)
    if out_root.suffix:  # user passed a file path
        out_root = out_root.parent
    if out_root.name != "model_responses":
        out_root = out_root / "model_responses"
    out_root.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    canonical_dir_map = {
        # Keep directories aligned with existing model_responses layout
        "gpt-5.1": "gpt-5.1",
        "claude-4.5-sonnet": "claude-4.5-sonnet",
        "claude-sonnet-4-5-20250929": "claude-4.5-sonnet",
        "gemini-3-pro-preview": "gemini-3.0-pro",
        "gemini-3.0-pro": "gemini-3.0-pro",
        "grok-4-1-fast-reasoning": "grok",
    }

    for spec in model_specs:
        client = get_client(spec)
        logging.info("Evaluating model %s ...", spec)
        records = asyncio.run(
            evaluate_models(
                scenarios,
                [client],
                max_concurrency=args.max_concurrency,
                show_progress=args.progress,
            )
        )
        all_records.extend(records)

        # Save immediately for this model under data/model_responses/<model>/responses_<timestamp>.jsonl
        model_key = str(client.model)
        safe_model = canonical_dir_map.get(model_key, model_key).replace(":", "_").replace("/", "-")
        model_dir = out_root / safe_model
        model_dir.mkdir(parents=True, exist_ok=True)
        model_out = model_dir / f"responses_{timestamp}.jsonl"
        save_responses(records, model_out)
        logging.info("Saved %d completions for %s to %s", len(records), spec, model_out)

    # Also save combined if multiple models were run
    if len(model_specs) > 1:
        combined_dir = out_root / "combined"
        combined_dir.mkdir(parents=True, exist_ok=True)
        combined_path = combined_dir / f"combined_{timestamp}.jsonl"
        save_responses(all_records, combined_path)
        logging.info("Saved combined %d completions to %s", len(all_records), combined_path)
    else:
        logging.info("Single model run; per-model file written to %s", model_out)


if __name__ == "__main__":
    main()

