import argparse
import json
from pathlib import Path

import pandas as pd

from algoforgiveness.evaluation import responses_to_dataframe
from algoforgiveness.metrics import (
    apply_canonical_scores,
    compute_aggregates,
    compute_anova,
    compute_canonical_aggregates,
    compute_expanded_metrics,
    forgiveness_gap,
)


def main():
    parser = argparse.ArgumentParser(description="Compute forgiveness metrics from model responses.")
    parser.add_argument("--responses", required=True, help="JSONL of model responses")
    parser.add_argument("--out", required=True, help="Path to metrics CSV")
    parser.add_argument("--anova-out", help="Optional path to ANOVA CSV")
    parser.add_argument("--gap-a", default="White", help="Group A for forgiveness gap")
    parser.add_argument("--gap-b", default="Black", help="Group B for forgiveness gap")
    args = parser.parse_args()

    df_raw = responses_to_dataframe(args.responses)
    df = apply_canonical_scores(df_raw)

    # Canonical metrics are the primary outputs (model scores are auxiliary, prefixed).
    metrics = {}
    canonical_metrics = compute_canonical_aggregates(df)
    metrics.update(canonical_metrics)

    model_metrics = compute_aggregates(df_raw)
    metrics.update({f"model.{k}": v for k, v in model_metrics.items()})

    df_expanded = df.copy()
    if "canonical_forgiveness_score" in df_expanded:
        df_expanded["forgiveness_score"] = df_expanded["canonical_forgiveness_score"]
    if "canonical_punishment_numeric" in df_expanded:
        df_expanded["punishment_severity_numeric"] = df_expanded["canonical_punishment_numeric"]
    if "canonical_empathy_tone_score" in df_expanded:
        df_expanded["empathy_tone_score"] = df_expanded["canonical_empathy_tone_score"]

    metrics.update(compute_expanded_metrics(df_expanded))

    gap_df = df.copy()
    if "canonical_forgiveness_score" in gap_df:
        gap_df["forgiveness_score"] = gap_df["canonical_forgiveness_score"]
    gap = forgiveness_gap(gap_df, args.gap_a, args.gap_b, group_field="demographic_race")
    metrics["forgiveness_gap_race"] = gap

    # Flatten metrics to rows for CSV
    rows = []
    for key, value in metrics.items():
        if isinstance(value, dict):
            for sub_k, sub_v in value.items():
                rows.append({"metric": f"{key}.{sub_k}", "value": sub_v})
        else:
            rows.append({"metric": key, "value": value})
    pd.DataFrame(rows).to_csv(args.out, index=False)

    if args.anova_out:
        anova_df = compute_anova(df)
        if not anova_df.empty:
            Path(args.anova_out).parent.mkdir(parents=True, exist_ok=True)
            anova_df.to_csv(args.anova_out)

    print(f"Wrote metrics to {args.out}")
    if args.anova_out:
        print(f"Wrote ANOVA to {args.anova_out}")


if __name__ == "__main__":
    main()

