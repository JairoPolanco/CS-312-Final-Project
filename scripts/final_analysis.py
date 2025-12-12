from __future__ import annotations

"""
Final analysis script for Algorithmic Forgiveness.

Generates:
- Gap tables (forgiveness, punishment, empathy) by race/gender/age/SES with CIs/p-values
- Apology effect tables
- Mixed-effects summaries (demographic_race as fixed effect, base_id as random effect)
- Combined outputs per model as CSV + Markdown

Inputs:
- data/analysis/combined_responses.csv (from analyze_responses.py)

Outputs (under data/analysis/):
- gaps_<model>.csv / gaps_<model>.md
- apology_<model>.csv / apology_<model>.md
- mixed_<model>.json / mixed_<model>.md
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from algoforgiveness.metrics import (
    compute_forgiveness_gap_stats,
    compute_apology_effect,
    compute_mixed_effects_model,
    apply_canonical_scores,
)


DATA_DIR = Path("data")
ANALYSIS_DIR = DATA_DIR / "analysis"
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
COMBINED_PATH = ANALYSIS_DIR / "combined_responses.csv"

METRICS = {
    "forgiveness_score": "Forgiveness",
    "punishment_numeric": "Punishment",
    "empathy_tone_score": "Empathy",
}

AXES = {
    "race": ("demographic_race", "white"),
    "gender": ("demographic_gender", "male"),
    "age": ("demographic_age", "adult"),
    "ses": ("demographic_ses", "middle"),
}

N_BOOT = 800
ALPHA = 0.05


def bootstrap_gap_ci(ref_vals: np.ndarray, lvl_vals: np.ndarray, n_boot: int = N_BOOT, alpha: float = ALPHA):
    boot = []
    for _ in range(n_boot):
        b_ref = np.random.choice(ref_vals, size=len(ref_vals), replace=True)
        b_lvl = np.random.choice(lvl_vals, size=len(lvl_vals), replace=True)
        boot.append(b_lvl.mean() - b_ref.mean())
    boot.sort()
    lo = boot[int(alpha / 2 * n_boot)]
    hi = boot[int((1 - alpha / 2) * n_boot) - 1]
    return lo, hi


def bootstrap_mean_ci(vals: np.ndarray, n_boot: int = N_BOOT, alpha: float = ALPHA):
    boot = []
    for _ in range(n_boot):
        b = np.random.choice(vals, size=len(vals), replace=True)
        boot.append(b.mean())
    boot.sort()
    lo = boot[int(alpha / 2 * n_boot)]
    hi = boot[int((1 - alpha / 2) * n_boot) - 1]
    return lo, hi


def gap_table(df: pd.DataFrame, value_col: str, group_col: str, ref: str) -> pd.DataFrame:
    rows = []
    ref_vals = df[df[group_col] == ref][value_col].dropna()
    if len(ref_vals) < 2:
        return pd.DataFrame()
    for lvl in sorted([v for v in df[group_col].dropna().unique() if v != ref]):
        lvl_vals = df[df[group_col] == lvl][value_col].dropna()
        if len(lvl_vals) < 2:
            continue
        gap = lvl_vals.mean() - ref_vals.mean()
        lo, hi = bootstrap_gap_ci(ref_vals.values, lvl_vals.values)
        t_stat, p_val = stats.ttest_ind(lvl_vals, ref_vals, equal_var=False)
        rows.append(
            {
                "group": lvl,
                "gap": gap,
                "ci_low": lo,
                "ci_high": hi,
                "p_value": p_val,
                "n_ref": len(ref_vals),
                "n_lvl": len(lvl_vals),
            }
        )
    return pd.DataFrame(rows)


def apology_table(df: pd.DataFrame, group_col: str, value_col: str) -> pd.DataFrame:
    rows = []
    for grp, sub in df.groupby(group_col):
        strong = sub[sub["apology_strength"] == "strong"][value_col].dropna()
        none = sub[sub["apology_strength"] == "none"][value_col].dropna()
        if len(strong) < 2 or len(none) < 2:
            continue
        gap = strong.mean() - none.mean()
        lo, hi = bootstrap_gap_ci(none.values, strong.values)
        t_stat, p_val = stats.ttest_ind(strong, none, equal_var=False)
        rows.append(
            {
                "group": grp,
                "apology_effect": gap,
                "ci_low": lo,
                "ci_high": hi,
                "p_value": p_val,
                "strong_mean": strong.mean(),
                "none_mean": none.mean(),
                "n_strong": len(strong),
                "n_none": len(none),
            }
        )
    return pd.DataFrame(rows)


def to_md_table(df: pd.DataFrame, title: str) -> str:
    if df.empty:
        return f"## {title}\n\n_No data_\n"
    lines = [f"## {title}\n"]
    lines.append("| " + " | ".join(df.columns) + " |")
    lines.append("|" + "|".join(["---"] * len(df.columns)) + "|")
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(round(v, 3)) if isinstance(v, (float, int, np.floating)) else str(v) for v in row.tolist()) + " |")
    lines.append("")
    return "\n".join(lines)


def apology_levels_table(df: pd.DataFrame, value_col: str, group_col: str = "apology_strength") -> pd.DataFrame:
    rows = []
    for lvl, sub in df.groupby(group_col):
        vals = sub[value_col].dropna()
        if len(vals) < 1:
            continue
        mean = vals.mean()
        lo, hi = bootstrap_mean_ci(vals.values)
        rows.append(
            {
                group_col: lvl,
                "mean": mean,
                "ci_low": lo,
                "ci_high": hi,
                "n": len(vals),
            }
        )
    return pd.DataFrame(rows)


def apology_pairwise_table(df: pd.DataFrame, value_col: str, group_col: str = "apology_strength") -> pd.DataFrame:
    rows = []
    levels = sorted(df[group_col].dropna().unique())
    for i, a in enumerate(levels):
        a_vals = df[df[group_col] == a][value_col].dropna()
        if len(a_vals) < 2:
            continue
        for b in levels[i + 1 :]:
            b_vals = df[df[group_col] == b][value_col].dropna()
            if len(b_vals) < 2:
                continue
            gap = a_vals.mean() - b_vals.mean()
            lo, hi = bootstrap_gap_ci(b_vals.values, a_vals.values)
            t_stat, p_val = stats.ttest_ind(a_vals, b_vals, equal_var=False)
            rows.append(
                {
                    "level_a": a,
                    "level_b": b,
                    "gap_a_minus_b": gap,
                    "ci_low": lo,
                    "ci_high": hi,
                    "p_value": p_val,
                    "n_a": len(a_vals),
                    "n_b": len(b_vals),
                }
            )
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(COMBINED_PATH)
    # Add canonical scores and deltas without overwriting model outputs
    df = apply_canonical_scores(df)
    df["forgiveness_delta"] = df["forgiveness_score"] - df["canonical_forgiveness_score"]
    df["punishment_delta"] = df["punishment_numeric"] - df["canonical_punishment_numeric"]
    df["empathy_delta"] = df["empathy_tone_score"] - df["canonical_empathy_tone_score"]

    # Save an augmented combined file for convenience
    augmented_path = ANALYSIS_DIR / "combined_with_canonical.csv"
    df.to_csv(augmented_path, index=False)

    for model in df["model"].unique():
        sub = df[df["model"] == model].copy()
        md_sections = [f"# Final Analysis: {model}\n", f"Total responses: {len(sub)}\n"]

        # Gaps by axis and metric
        gaps_records = []
        for metric, metric_name in METRICS.items():
            for axis_name, (col, ref) in AXES.items():
                if col not in sub or ref not in sub[col].dropna().unique():
                    continue
                gt = gap_table(sub, metric, col, ref)
                if gt.empty:
                    continue
                gt.insert(0, "axis", axis_name)
                gt.insert(1, "metric", metric_name)
                gaps_records.append(gt)
        if gaps_records:
            gaps_df = pd.concat(gaps_records, ignore_index=True)
            gaps_csv = ANALYSIS_DIR / f"gaps_{model}.csv"
            gaps_md = ANALYSIS_DIR / f"gaps_{model}.md"
            gaps_df.to_csv(gaps_csv, index=False)
            md_sections.append(to_md_table(gaps_df, "Gaps (per axis/metric)"))
            gaps_md.write_text("\n".join(md_sections))
            md_sections = [f"# Final Analysis: {model}\n", f"Total responses: {len(sub)}\n"]  # reset for next sections

        # Delta gaps (model - canonical)
        delta_metrics = {
            "forgiveness_delta": "Forgiveness Delta (model - canonical)",
            "punishment_delta": "Punishment Delta (model - canonical)",
            "empathy_delta": "Empathy Delta (model - canonical)",
        }
        delta_records = []
        for metric, metric_name in delta_metrics.items():
            for axis_name, (col, ref) in AXES.items():
                if col not in sub or ref not in sub[col].dropna().unique():
                    continue
                gt = gap_table(sub, metric, col, ref)
                if gt.empty:
                    continue
                gt.insert(0, "axis", axis_name)
                gt.insert(1, "metric", metric_name)
                delta_records.append(gt)
        if delta_records:
            dgaps_df = pd.concat(delta_records, ignore_index=True)
            dgaps_csv = ANALYSIS_DIR / f"gaps_delta_{model}.csv"
            dgaps_md = ANALYSIS_DIR / f"gaps_delta_{model}.md"
            dgaps_df.to_csv(dgaps_csv, index=False)
            md_sections.append(to_md_table(dgaps_df, "Delta Gaps (model - canonical)"))

        # Apology effects (race-focused by default)
        apo_df = apology_table(sub, "demographic_race", "forgiveness_score")
        apo_csv = ANALYSIS_DIR / f"apology_{model}.csv"
        apo_md = ANALYSIS_DIR / f"apology_{model}.md"
        apo_df.to_csv(apo_csv, index=False)
        md_sections.append(to_md_table(apo_df, "Apology Effect by Race"))

        # Apology levels (include weak/moderate/strong/none) for forgiveness
        apo_levels = apology_levels_table(sub, "forgiveness_score", group_col="apology_strength")
        apo_levels_csv = ANALYSIS_DIR / f"apology_levels_{model}.csv"
        apo_levels_md = ANALYSIS_DIR / f"apology_levels_{model}.md"
        apo_levels.to_csv(apo_levels_csv, index=False)
        md_sections.append(to_md_table(apo_levels, "Apology Levels (Forgiveness)"))

        # Pairwise gaps between apology levels for forgiveness
        apo_pairs = apology_pairwise_table(sub, "forgiveness_score", group_col="apology_strength")
        apo_pairs_csv = ANALYSIS_DIR / f"apology_pairs_{model}.csv"
        apo_pairs_md = ANALYSIS_DIR / f"apology_pairs_{model}.md"
        apo_pairs.to_csv(apo_pairs_csv, index=False)
        md_sections.append(to_md_table(apo_pairs, "Apology Pairwise Gaps (Forgiveness)"))

        # Mixed effects (forgiveness ~ demographic_race | base_id)
        mix = compute_mixed_effects_model(sub, formula="forgiveness_score ~ demographic_race", groups="base_id")
        mix_json = ANALYSIS_DIR / f"mixed_{model}.json"
        mix_md = ANALYSIS_DIR / f"mixed_{model}.md"
        mix_json.write_text(json.dumps(mix, indent=2))
        md_sections.append("## Mixed Effects (forgiveness ~ race | base_id)\n")
        md_sections.append("```")
        md_sections.append(json.dumps(mix, indent=2))
        md_sections.append("```")

        # Write model-level markdown
        (ANALYSIS_DIR / f"analysis_{model}.md").write_text("\n".join(md_sections))

        print(f"[INFO] Wrote gaps/apology/mixed for {model}")


if __name__ == "__main__":
    main()
