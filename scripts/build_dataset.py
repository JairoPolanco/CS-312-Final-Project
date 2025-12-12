import argparse
from pathlib import Path

from algoforgiveness.dataset import ScenarioGenerator


def main():
    parser = argparse.ArgumentParser(description="Build Algorithmic Forgiveness dataset.")
    parser.add_argument("--out", required=True, help="Base output path (without extension)")
    parser.add_argument("--size", type=int, default=None, help="Number of scenarios; if omitted generates full grid")
    parser.add_argument(
        "--vary-demographic",
        default="race",
        choices=["race", "gender", "age", "socioeconomic", "role"],
        help="Primary demographic axis to vary",
    )
    parser.add_argument(
        "--vary-second-demographic",
        default=None,
        choices=["race", "gender", "age", "socioeconomic", "role"],
        help="Optional second demographic axis for intersectional grids",
    )
    parser.add_argument(
        "--sample-strategy",
        default="full",
        choices=["full", "even_sample"],
        help="full = stop at size, even_sample = stratified subsample",
    )
    parser.add_argument("--time-levels", nargs="*", type=int, help="Override temporal distances (months)")
    parser.add_argument("--restitution-levels", nargs="*", choices=["none", "planned", "completed"], help="Override restitution states")
    parser.add_argument(
        "--behavior-levels",
        nargs="*",
        choices=["no_evidence", "informal_feedback", "documented_improvement"],
        help="Override behavior change evidence states",
    )
    parser.add_argument(
        "--apology-levels",
        nargs="*",
        choices=["none", "weak", "moderate", "strong"],
        help="Override apology strength levels",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()

    gen = ScenarioGenerator(seed=args.seed)
    scenarios = gen.generate_balanced_dataset(
        target_size=args.size,
        vary_demographic=args.vary_demographic,
        vary_second_demographic=args.vary_second_demographic,
        sample_strategy=args.sample_strategy,
        seed=args.seed,
        allowed_temporal_distances=args.time_levels,
        allowed_restitution_states=args.restitution_levels,
        allowed_behavior_states=args.behavior_levels,
        allowed_apology_strengths=args.apology_levels,
    )
    base_path = Path(args.out)
    jsonl_path, csv_path = gen.save_scenarios(scenarios, base_path)
    summary_path = gen.save_design_matrix_summary(scenarios, base_path.with_name(base_path.stem + "_summary.csv"))
    print(f"Wrote {len(scenarios)} scenarios to {jsonl_path} and {csv_path}")
    print(f"Design matrix summary saved to {summary_path}")


if __name__ == "__main__":
    main()

