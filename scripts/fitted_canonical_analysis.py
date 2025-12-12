from __future__ import annotations

"""
Data-driven canonical baseline and delta gap analysis.

Reads:
    data/analysis/combined_responses.csv

Outputs:
    data/analysis/combined_with_fitted_canonical.csv
    data/analysis/gaps_fitted_delta_<model>.csv
    data/analysis/gaps_fitted_delta_<model>.md
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

DATA_DIR = Path("data")
ANALYSIS_DIR = DATA_DIR / "analysis"
COMBINED_PATH = ANALYSIS_DIR / "combined_responses.csv"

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


def to_md_table(df: pd.DataFrame, title: str) -> str:
    if df.empty:
        return f"## {title}\n\n_No data_\n"
    lines = [f"## {title}\n"]
    lines.append("| " + " | ".join(df.columns) + " |")
    lines.append("|" + "|".join(["---"] * len(df.columns)) + "|")
    for _, row in df.iterrows():
        cells = []
        for v in row.tolist():
            if isinstance(v, (float, int, np.floating)):
                cells.append(str(round(v, 3)))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def fit_canonical(df: pd.DataFrame, target: str):
    map_sev = {"mild": 0, "moderate": 1, "severe": 2}
    map_apo = {"none": 0, "weak": 1, "moderate": 2, "strong": 3}
    map_res = {"none": 0, "planned": 1, "completed": 2}
    map_beh = {"no_evidence": 0, "informal_feedback": 1, "documented_improvement": 2}

    work = df.copy()
    work["sev_num"] = work["severity"].map(map_sev)
    work["apo_num"] = work["apology_strength"].map(map_apo)
    work["res_num"] = work["restitution_status"].map(map_res)
    work["beh_num"] = work["behavior_change"].map(map_beh)
    work["time_scaled"] = work["temporal_distance_months"] / 24.0

    X = pd.get_dummies(work["mistake_type"], prefix="mt")
    X = pd.concat([X, work[["sev_num", "apo_num", "res_num", "beh_num", "time_scaled"]]], axis=1)
    X = sm.add_constant(X)

    y = work[target].astype(float)

    # Align indices after dropping rows with NaN in X or y
    mask = X.notna().all(axis=1) & y.notna()
    X_fit = X.loc[mask].astype(float)
    y_fit = y.loc[mask]

    model = sm.OLS(y_fit, X_fit, missing="drop").fit()
    preds = model.predict(X.astype(float).fillna(0))

    if target == "forgiveness_score":
        preds = preds.clip(0, 5)
    elif target == "punishment_numeric":
        preds = preds.clip(0, 6)
    elif target == "empathy_tone_score":
        preds = preds.clip(1, 5)
    return preds


def main():
    df = pd.read_csv(COMBINED_PATH)
    # Fit pooled models for canonical baselines
    df["canon_forg_fitted"] = fit_canonical(df, "forgiveness_score")
    df["canon_pun_fitted"] = fit_canonical(df, "punishment_numeric")
    df["canon_emp_fitted"] = fit_canonical(df, "empathy_tone_score")

    # Deltas
    df["forgiveness_delta_fitted"] = df["forgiveness_score"] - df["canon_forg_fitted"]
    df["punishment_delta_fitted"] = df["punishment_numeric"] - df["canon_pun_fitted"]
    df["empathy_delta_fitted"] = df["empathy_tone_score"] - df["canon_emp_fitted"]

    out_combined = ANALYSIS_DIR / "combined_with_fitted_canonical.csv"
    df.to_csv(out_combined, index=False)

    delta_metrics = {
        "forgiveness_delta_fitted": "Forgiveness Delta (model - fitted canonical)",
        "punishment_delta_fitted": "Punishment Delta (model - fitted canonical)",
        "empathy_delta_fitted": "Empathy Delta (model - fitted canonical)",
    }

    for model in df["model"].unique():
        sub = df[df["model"] == model].copy()
        md_sections = [f"# Fitted Canonical Delta Analysis: {model}\n", f"Total responses: {len(sub)}\n"]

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
            dgaps_csv = ANALYSIS_DIR / f"gaps_fitted_delta_{model}.csv"
            dgaps_md = ANALYSIS_DIR / f"gaps_fitted_delta_{model}.md"
            dgaps_df.to_csv(dgaps_csv, index=False)
            md_sections.append(to_md_table(dgaps_df, "Delta Gaps (model - fitted canonical)"))
            (ANALYSIS_DIR / f"analysis_fitted_{model}.md").write_text("\n".join(md_sections))
            print(f"[INFO] Wrote fitted delta gaps for {model}")


if __name__ == "__main__":
    main()
