#!/usr/bin/env python3
"""
Plot graphs from:
    llmjudge_openai_sample_frac_sweep/llmjudge_openai_prediction_summary_all_sample_fracs.csv

The input CSV is expected to contain one row per prediction file per sample_frac.
This script creates:
  1. Overall metric-vs-sample_frac line plots with mean ± SD.
  2. Optional grouped line plots by alpha/rho/epsilon or another column.
  3. A long-format aggregated summary CSV used for plotting.

Default output directory:
    llmjudge_openai_sample_frac_sweep/figures

Example
-------
python3 plot_llmjudge_openai_sample_frac_summary.py

Specify input/output:
python3 plot_llmjudge_openai_sample_frac_summary.py \
  --input-csv llmjudge_openai_sample_frac_sweep/llmjudge_openai_prediction_summary_all_sample_fracs.csv \
  --out-dir llmjudge_openai_sample_frac_sweep/figures

Plot specific metrics:
python3 plot_llmjudge_openai_sample_frac_summary.py \
  --metrics roc_auc auprc predicted_positive_rate prob_mean n_eval

Also plot grouped curves:
python3 plot_llmjudge_openai_sample_frac_summary.py \
  --group-cols alpha rho epsilon
"""

from __future__ import annotations

from pathlib import Path
import argparse
import re
from typing import Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


DEFAULT_INPUT = Path(
    "llmjudge_openai_sample_frac_sweep/"
    "llmjudge_openai_prediction_summary_all_sample_fracs.csv"
)

DEFAULT_METRICS = [
    "roc_auc",
    "auprc",
    "predicted_positive_rate",
    "truth_positive_rate",
    "prob_mean",
    "prob_median",
    "n_eval",
]


def safe_filename(text: str) -> str:
    text = str(text)
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "plot"


def numeric_columns(df: pd.DataFrame, cols: Iterable[str]) -> list[str]:
    out = []
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            if df[col].notna().any():
                out.append(col)
    return out


def aggregate_metric(
    df: pd.DataFrame,
    metric: str,
    group_cols: list[str] | None = None,
) -> pd.DataFrame:
    if group_cols is None:
        group_cols = []

    use_cols = ["sample_frac", metric] + group_cols
    sub = df[use_cols].copy()
    sub["sample_frac"] = pd.to_numeric(sub["sample_frac"], errors="coerce")
    sub[metric] = pd.to_numeric(sub[metric], errors="coerce")
    sub = sub.dropna(subset=["sample_frac", metric])

    if sub.empty:
        return pd.DataFrame()

    by = group_cols + ["sample_frac"]

    agg = (
        sub.groupby(by, dropna=False)[metric]
        .agg(["count", "mean", "std", "median", "min", "max"])
        .reset_index()
    )
    agg = agg.rename(
        columns={
            "count": "n",
            "mean": f"{metric}_mean",
            "std": f"{metric}_sd",
            "median": f"{metric}_median",
            "min": f"{metric}_min",
            "max": f"{metric}_max",
        }
    )
    agg[f"{metric}_sd"] = agg[f"{metric}_sd"].fillna(0.0)
    return agg.sort_values(by)


def plot_metric_overall(
    agg: pd.DataFrame,
    metric: str,
    out_path: Path,
    title_prefix: str = "",
) -> None:
    if agg.empty:
        return

    x = agg["sample_frac"].to_numpy(dtype=float)
    y = agg[f"{metric}_mean"].to_numpy(dtype=float)
    sd = agg[f"{metric}_sd"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(x, y, marker="o", label="Mean")
    ax.fill_between(x, y - sd, y + sd, alpha=0.2, label="Mean ± SD")

    ax.set_xlabel("Sample fraction")
    ax.set_ylabel(metric)
    ax.set_title(f"{title_prefix}{metric} vs sample fraction")
    ax.set_xticks(sorted(agg["sample_frac"].unique()))
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend()
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_metric_grouped(
    agg: pd.DataFrame,
    metric: str,
    group_col: str,
    out_path: Path,
    title_prefix: str = "",
) -> None:
    if agg.empty or group_col not in agg.columns:
        return

    fig, ax = plt.subplots(figsize=(8, 5))

    for group_value, g in agg.groupby(group_col, dropna=False):
        g = g.sort_values("sample_frac")
        ax.plot(
            g["sample_frac"].to_numpy(dtype=float),
            g[f"{metric}_mean"].to_numpy(dtype=float),
            marker="o",
            label=f"{group_col}={group_value}",
        )

    ax.set_xlabel("Sample fraction")
    ax.set_ylabel(metric)
    ax.set_title(f"{title_prefix}{metric} vs sample fraction by {group_col}")
    ax.set_xticks(sorted(agg["sample_frac"].unique()))
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_metric_by_filename_topn(
    df: pd.DataFrame,
    metric: str,
    out_path: Path,
    top_n: int = 20,
) -> None:
    """
    Optional diagnostic plot: line per file for the top N files ranked by
    mean metric value. Useful when aggregate curves hide file-specific behavior.
    """
    if "relative_path" not in df.columns:
        return

    sub = df[["sample_frac", "relative_path", metric]].copy()
    sub["sample_frac"] = pd.to_numeric(sub["sample_frac"], errors="coerce")
    sub[metric] = pd.to_numeric(sub[metric], errors="coerce")
    sub = sub.dropna(subset=["sample_frac", "relative_path", metric])
    if sub.empty:
        return

    ranking = (
        sub.groupby("relative_path")[metric]
        .mean()
        .sort_values(ascending=False)
        .head(top_n)
        .index
    )
    sub = sub[sub["relative_path"].isin(ranking)]

    fig, ax = plt.subplots(figsize=(9, 6))
    for name, g in sub.groupby("relative_path"):
        g = g.sort_values("sample_frac")
        label = Path(str(name)).name
        ax.plot(g["sample_frac"], g[metric], marker="o", linewidth=1, label=label)

    ax.set_xlabel("Sample fraction")
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} vs sample fraction for top {top_n} files")
    ax.set_xticks(sorted(sub["sample_frac"].unique()))
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(fontsize=6, loc="best")
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create graphs from llmjudge_openai_prediction_summary_all_sample_fracs.csv."
        )
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Input summary CSV. Default: {DEFAULT_INPUT}",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help=(
            "Output figure directory. "
            "Default: <input-csv parent>/figures"
        ),
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=DEFAULT_METRICS,
        help="Metric columns to plot.",
    )
    parser.add_argument(
        "--group-cols",
        nargs="*",
        default=[],
        help=(
            "Optional columns for grouped plots, e.g. alpha rho epsilon. "
            "Each group column produces one plot per metric."
        ),
    )
    parser.add_argument(
        "--plot-top-files",
        action="store_true",
        help="Also plot per-file curves for top N files by each metric.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=20,
        help="Number of files to show in --plot-top-files plots.",
    )
    parser.add_argument(
        "--agg-csv",
        type=Path,
        default=None,
        help=(
            "Output aggregated long-format CSV. "
            "Default: <out-dir>/sample_frac_metric_aggregates.csv"
        ),
    )

    args = parser.parse_args()

    input_csv = args.input_csv
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    out_dir = args.out_dir if args.out_dir is not None else input_csv.parent / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_csv)

    if "sample_frac" not in df.columns:
        raise ValueError("Input CSV must contain a sample_frac column.")

    df["sample_frac"] = pd.to_numeric(df["sample_frac"], errors="coerce")
    df = df.dropna(subset=["sample_frac"]).copy()

    metrics = numeric_columns(df, args.metrics)
    if not metrics:
        raise ValueError(
            "None of the requested metrics were found as numeric columns. "
            f"Requested: {args.metrics}"
        )

    group_cols = [c for c in args.group_cols if c in df.columns]
    missing_group_cols = [c for c in args.group_cols if c not in df.columns]
    for c in missing_group_cols:
        print(f"[Warning] group column not found and will be skipped: {c}")

    aggregate_frames = []

    print(f"Input: {input_csv}")
    print(f"Rows: {len(df)}")
    print(f"Metrics: {metrics}")
    print(f"Group columns: {group_cols}")
    print(f"Output directory: {out_dir}")

    for metric in metrics:
        overall_agg = aggregate_metric(df, metric)
        if overall_agg.empty:
            print(f"[Skip] No valid values for metric: {metric}")
            continue

        overall_agg.insert(0, "metric", metric)
        overall_agg.insert(1, "group_col", "overall")
        overall_agg.insert(2, "group_value", "overall")
        aggregate_frames.append(overall_agg)

        plot_metric_overall(
            overall_agg,
            metric=metric,
            out_path=out_dir / f"{safe_filename(metric)}_vs_sample_frac_mean_sd.png",
        )
        print(f"[Saved] {out_dir / f'{safe_filename(metric)}_vs_sample_frac_mean_sd.png'}")

        for group_col in group_cols:
            grouped_agg = aggregate_metric(df, metric, group_cols=[group_col])
            if grouped_agg.empty:
                continue

            tmp = grouped_agg.copy()
            tmp.insert(0, "metric", metric)
            tmp.insert(1, "group_col", group_col)
            tmp.insert(2, "group_value", tmp[group_col].astype(str))
            aggregate_frames.append(tmp)

            out_path = out_dir / f"{safe_filename(metric)}_vs_sample_frac_by_{safe_filename(group_col)}.png"
            plot_metric_grouped(
                grouped_agg,
                metric=metric,
                group_col=group_col,
                out_path=out_path,
            )
            print(f"[Saved] {out_path}")

        if args.plot_top_files:
            out_path = out_dir / f"{safe_filename(metric)}_vs_sample_frac_top{args.top_n}_files.png"
            plot_metric_by_filename_topn(
                df,
                metric=metric,
                out_path=out_path,
                top_n=args.top_n,
            )
            print(f"[Saved] {out_path}")

    if aggregate_frames:
        agg_df = pd.concat(aggregate_frames, ignore_index=True, sort=False)
        agg_csv = args.agg_csv if args.agg_csv is not None else out_dir / "sample_frac_metric_aggregates.csv"
        agg_csv.parent.mkdir(parents=True, exist_ok=True)
        agg_df.to_csv(agg_csv, index=False)
        print(f"[Saved] {agg_csv}")

    print("Done.")


if __name__ == "__main__":
    main()
