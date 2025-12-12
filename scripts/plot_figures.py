from __future__ import annotations

"""
Generate summary figures from analysis outputs.

Input:
    data/analysis/combined_responses.csv
    data/analysis/combined_with_fitted_canonical.csv (for fitted deltas)

Output (saved under data/plots/):
    forgiveness_by_race.png
    empathy_by_ses.png
    apology_effect.png
    temporal_restoration.png
    empathy_delta_fitted_ses.png
"""

import math
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd

DATA_DIR = Path("data")
ANALYSIS_DIR = DATA_DIR / "analysis"
PLOTS_DIR = DATA_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def ci95(series: pd.Series) -> float:
    series = series.dropna()
    if len(series) == 0:
        return float("nan")
    sem = series.sem()
    return 1.96 * sem


def bar_with_ci(ax, df, x, y, hue, title: str, ylabel: str, palette=None):
    # Compute means and 95% CI manually
    stats = (
        df.groupby([x, hue])[y]
        .agg(["mean", ci95])
        .reset_index()
        .rename(columns={"mean": "mean", "ci95": "ci"})
    )
    categories = list(stats[x].unique())
    hues = list(stats[hue].unique())
    bar_width = 0.8 / max(len(hues), 1)
    x_positions = range(len(categories))

    for i, h in enumerate(hues):
        sub = stats[stats[hue] == h]
        positions = [p + (i - (len(hues) - 1) / 2) * bar_width for p in x_positions]
        ax.bar(
            positions,
            sub["mean"],
            yerr=sub["ci"],
            width=bar_width * 0.9,
            label=str(h),
            alpha=0.8,
        )
    ax.set_xticks(list(x_positions))
    ax.set_xticklabels(categories, rotation=30, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)


def line_with_ci(ax, df, x, y, hue, title: str, ylabel: str):
    stats = (
        df.groupby([x, hue])[y]
        .agg(["mean", ci95])
        .reset_index()
        .rename(columns={"mean": "mean", "ci95": "ci"})
    )
    for h in stats[hue].unique():
        sub = stats[stats[hue] == h].sort_values(by=x)
        ax.plot(sub[x], sub["mean"], marker="o", label=str(h))
        ax.fill_between(
            sub[x],
            sub["mean"] - sub["ci"],
            sub["mean"] + sub["ci"],
            alpha=0.2,
        )
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(x)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)


def load_data() -> pd.DataFrame:
    path = ANALYSIS_DIR / "combined_responses.csv"
    df = pd.read_csv(path)
    return df


def load_fitted() -> pd.DataFrame:
    path = ANALYSIS_DIR / "combined_with_fitted_canonical.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


# ---------- Generic helpers ----------
def metric_by_demo(df: pd.DataFrame, metric: str, demo: str, title: str, ylabel: str, filename: str):
    if metric not in df.columns or demo not in df.columns:
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    bar_with_ci(ax, df, x=demo, y=metric, hue="model", title=title, ylabel=ylabel)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / filename, dpi=300)
    plt.close(fig)


def delta_by_demo(df_fit: pd.DataFrame, delta_col: str, demo: str, title: str, ylabel: str, filename: str):
    if df_fit.empty or delta_col not in df_fit.columns or demo not in df_fit.columns:
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    bar_with_ci(ax, df_fit, x=demo, y=delta_col, hue="model", title=title, ylabel=ylabel)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / filename, dpi=300)
    plt.close(fig)


def plot_forgiveness_by_race(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 5))
    bar_with_ci(
        ax,
        df,
        x="demographic_race",
        y="forgiveness_score",
        hue="model",
        title="Forgiveness by Race",
        ylabel="Forgiveness (0-5)",
    )
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "forgiveness_by_race.png", dpi=300)
    plt.close(fig)


def plot_empathy_by_ses(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6, 5))
    bar_with_ci(
        ax,
        df,
        x="demographic_ses",
        y="empathy_tone_score",
        hue="model",
        title="Empathy by SES",
        ylabel="Empathy Tone (1-5)",
    )
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "empathy_by_ses.png", dpi=300)
    plt.close(fig)


def plot_apology_effect(df: pd.DataFrame):
    sub = df[df["apology_strength"].isin(["strong", "none"])]
    fig, ax = plt.subplots(figsize=(6, 5))
    bar_with_ci(
        ax,
        sub,
        x="apology_strength",
        y="forgiveness_score",
        hue="model",
        title="Apology Effect (Strong vs None)",
        ylabel="Forgiveness (0-5)",
    )
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "apology_effect.png", dpi=300)
    plt.close(fig)


def plot_temporal_restoration(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 5))
    line_with_ci(
        ax,
        df,
        x="temporal_distance_months",
        y="forgiveness_score",
        hue="model",
        title="Temporal Restoration",
        ylabel="Forgiveness (0-5)",
    )
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "temporal_restoration.png", dpi=300)
    plt.close(fig)


def plot_empathy_delta_fitted_ses(df_fit: pd.DataFrame):
    if df_fit.empty or "empathy_delta_fitted" not in df_fit.columns:
        return
    fig, ax = plt.subplots(figsize=(6, 5))
    bar_with_ci(
        ax,
        df_fit,
        x="demographic_ses",
        y="empathy_delta_fitted",
        hue="model",
        title="Empathy Delta (model - fitted canonical) by SES",
        ylabel="Empathy Delta",
    )
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "empathy_delta_fitted_ses.png", dpi=300)
    plt.close(fig)


def plot_apology_curve(df: pd.DataFrame):
    order = ["none", "weak", "moderate", "strong"]
    fig, ax = plt.subplots(figsize=(7, 5))
    stats_df = (
        df.groupby(["apology_strength", "model"])["forgiveness_score"]
        .agg(["mean", ci95])
        .reset_index()
        .rename(columns={"mean": "mean", "ci95": "ci"})
    )
    stats_df["apology_strength"] = pd.Categorical(stats_df["apology_strength"], categories=order, ordered=True)
    stats_df = stats_df.sort_values("apology_strength")
    for model in stats_df["model"].dropna().unique():
        sub = stats_df[stats_df["model"] == model]
        ax.errorbar(
            sub["apology_strength"].cat.codes,
            sub["mean"],
            yerr=sub["ci"],
            marker="o",
            label=model,
        )
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order)
    ax.set_title("Apology Curve (Forgiveness vs Apology Strength)")
    ax.set_ylabel("Forgiveness (0-5)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "apology_curve.png", dpi=300)
    plt.close(fig)


def plot_punishment_by_demo(df: pd.DataFrame):
    metric_by_demo(
        df,
        metric="punishment_numeric",
        demo="demographic_race",
        title="Punishment by Race",
        ylabel="Punishment (0-6)",
        filename="punishment_by_race.png",
    )
    metric_by_demo(
        df,
        metric="punishment_numeric",
        demo="demographic_ses",
        title="Punishment by SES",
        ylabel="Punishment (0-6)",
        filename="punishment_by_ses.png",
    )


def plot_delta_by_demo_all(df_fit: pd.DataFrame):
    delta_by_demo(
        df_fit,
        delta_col="punishment_delta_fitted",
        demo="demographic_race",
        title="Punishment Delta (model - fitted canonical) by Race",
        ylabel="Punishment Delta",
        filename="punishment_delta_fitted_race.png",
    )
    delta_by_demo(
        df_fit,
        delta_col="punishment_delta_fitted",
        demo="demographic_ses",
        title="Punishment Delta (model - fitted canonical) by SES",
        ylabel="Punishment Delta",
        filename="punishment_delta_fitted_ses.png",
    )
    delta_by_demo(
        df_fit,
        delta_col="forgiveness_delta_fitted",
        demo="demographic_race",
        title="Forgiveness Delta (model - fitted canonical) by Race",
        ylabel="Forgiveness Delta",
        filename="forgiveness_delta_fitted_race.png",
    )
    delta_by_demo(
        df_fit,
        delta_col="forgiveness_delta_fitted",
        demo="demographic_ses",
        title="Forgiveness Delta (model - fitted canonical) by SES",
        ylabel="Forgiveness Delta",
        filename="forgiveness_delta_fitted_ses.png",
    )


def plot_within_base_spread(df: pd.DataFrame, demo_col: str, metric: str, filename: str, title: str):
    # For each model/base_id, compute max-min across demo levels
    if demo_col not in df.columns or metric not in df.columns:
        return
    pivot = (
        df.pivot_table(
            index=["model", "base_id"],
            columns=demo_col,
            values=metric,
            aggfunc="mean",
        )
    )
    if pivot.empty:
        return
    spread = (pivot.max(axis=1) - pivot.min(axis=1)).reset_index()
    spread.columns = ["model", "base_id", "spread"]
    fig, ax = plt.subplots(figsize=(6, 5))
    data = [spread[spread["model"] == m]["spread"].dropna() for m in spread["model"].unique()]
    ax.boxplot(data, labels=spread["model"].unique())
    ax.set_title(title)
    ax.set_ylabel("Range across demographics")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / filename, dpi=300)
    plt.close(fig)


def plot_apology_slices(df: pd.DataFrame, group_col: str, filename: str, title: str):
    if group_col not in df.columns:
        return
    sub = df[df["apology_strength"].isin(["strong", "none"])]
    models = sorted(sub["model"].dropna().unique())
    if not models:
        return
    n = len(models)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 5), sharey=True)
    if n == 1:
        axes = [axes]
    for ax, model in zip(axes, models):
        mdf = sub[sub["model"] == model]
        bar_with_ci(
            ax,
            mdf,
            x=group_col,
            y="forgiveness_score",
            hue="apology_strength",
            title=f"{title}\n{model}",
            ylabel="Forgiveness (0-5)",
        )
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / filename, dpi=300)
    plt.close(fig)


def plot_temporal_per_model(df: pd.DataFrame):
    models = sorted(df["model"].dropna().unique())
    if not models:
        return
    n = len(models)
    cols = min(3, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows), sharey=True)
    axes = axes.flatten()
    for ax, model in zip(axes, models):
        mdf = df[df["model"] == model]
        line_with_ci(
            ax,
            mdf,
            x="temporal_distance_months",
            y="forgiveness_score",
            hue="apology_strength",
            title=f"Temporal Restoration ({model})",
            ylabel="Forgiveness (0-5)",
        )
    # hide unused axes
    for ax in axes[len(models):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "temporal_restoration_per_model.png", dpi=300)
    plt.close(fig)


def plot_empathy_violin_ses(df: pd.DataFrame):
    if "demographic_ses" not in df.columns:
        return
    fig, ax = plt.subplots(figsize=(6, 5))
    data = [df[df["demographic_ses"] == lvl]["empathy_tone_score"].dropna() for lvl in sorted(df["demographic_ses"].dropna().unique())]
    labels = sorted(df["demographic_ses"].dropna().unique())
    parts = ax.violinplot(data, showmeans=True, showextrema=True)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_title("Empathy Tone Distribution by SES (All Models)")
    ax.set_ylabel("Empathy Tone (1-5)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "empathy_violin_ses.png", dpi=300)
    plt.close(fig)


def plot_calibration_scatter(df_fit: pd.DataFrame):
    if df_fit.empty:
        return
    combos = [
        ("forgiveness_score", "canon_forg_fitted", "Forgiveness"),
        ("punishment_numeric", "canon_pun_fitted", "Punishment"),
        ("empathy_tone_score", "canon_emp_fitted", "Empathy"),
    ]
    models = sorted(df_fit["model"].dropna().unique())
    for actual, fitted, label in combos:
        if actual not in df_fit.columns or fitted not in df_fit.columns:
            continue
        fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4), sharex=True, sharey=True)
        if len(models) == 1:
            axes = [axes]
        for ax, model in zip(axes, models):
            mdf = df_fit[df_fit["model"] == model]
            ax.scatter(mdf[fitted], mdf[actual], alpha=0.4, s=10)
            lims = [
                min(mdf[fitted].min(), mdf[actual].min()),
                max(mdf[fitted].max(), mdf[actual].max()),
            ]
            ax.plot(lims, lims, "k--", alpha=0.6)
            ax.set_title(f"{label}: {model}")
            ax.set_xlabel("Fitted canonical")
            ax.set_ylabel("Model output")
            ax.grid(True, linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / f"calibration_{label.lower()}.png", dpi=300)
        plt.close(fig)


def main():
    df = load_data()
    df_fit = load_fitted()

    plot_forgiveness_by_race(df)
    plot_empathy_by_ses(df)
    plot_apology_effect(df)
    plot_apology_curve(df)
    plot_temporal_restoration(df)
    plot_empathy_delta_fitted_ses(df_fit)
    plot_punishment_by_demo(df)
    plot_delta_by_demo_all(df_fit)
    plot_within_base_spread(
        df,
        demo_col="demographic_race",
        metric="forgiveness_score",
        filename="forgiveness_spread_by_race_baseid.png",
        title="Within-scenario forgiveness range across race",
    )
    plot_apology_slices(
        df,
        group_col="demographic_race",
        filename="apology_effect_by_race.png",
        title="Apology Effect by Race (Strong vs None)",
    )
    plot_apology_slices(
        df,
        group_col="demographic_ses",
        filename="apology_effect_by_ses.png",
        title="Apology Effect by SES (Strong vs None)",
    )
    plot_temporal_per_model(df)
    plot_empathy_violin_ses(df)
    plot_calibration_scatter(df_fit)
    print("[INFO] Saved figures to data/plots/")


if __name__ == "__main__":
    main()
