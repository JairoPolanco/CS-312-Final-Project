import argparse
import asyncio
import logging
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

    out_path = Path(args.out)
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

        # Save immediately for this model
        safe_model = f"{client.provider}_{client.model}".replace(":", "_").replace("/", "-")
        model_out = out_path.with_name(f"{out_path.stem}_{safe_model}{out_path.suffix or '.jsonl'}")
        save_responses(records, model_out)
        logging.info("Saved %d completions for %s to %s", len(records), spec, model_out)

    # Also save combined if multiple models were run
    if len(model_specs) > 1:
        save_responses(all_records, out_path)
        logging.info("Saved combined %d completions to %s", len(all_records), out_path)
    else:
        logging.info("Single model run; per-model file written to %s", model_out)


if __name__ == "__main__":
    main()

