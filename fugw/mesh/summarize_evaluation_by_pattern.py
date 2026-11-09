#!/usr/bin/env python3

"""Summarize MeSH evaluation metrics by true-pair ratio.

Adapted from meddic/summarize_evaluation_by_pattern.py. Input must be an
already evaluated summary CSV with accuracy_top_pi, roc_auc and auprc;
raw matching CSVs under output/openai do not contain these metrics.
Defaults are resolved relative to this script, independent of the cwd.
Without --input, summaries in output/* are discovered automatically and
written to matching subdirectories of evaluation_summary_plots.
"""

from pathlib import Path
import argparse
import re

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent


def extract_truepairs_id(path_text: str) -> str | None:
    """
    Extract a group such as truepairs0_2 or truepairs1_0 from a file path.
    """

    if pd.isna(path_text):
        return None

    # A filename contains both source and target ratios. Grouping is only
    # unambiguous when these agree, as they do in the MeSH output files.
    matches = re.findall(r"truepairs([01]_\d+)(?=_|\.|$)", Path(str(path_text)).name)
    if not matches:
        return None
    ratios = {float(value.replace("_", ".")) for value in matches}
    if len(ratios) != 1 or not 0 <= next(iter(ratios)) <= 1:
        raise ValueError(f"Invalid or inconsistent true-pair ratios: {path_text}")
    return f"truepairs{matches[0]}"


def _ratio(group: str) -> float:
    return float(group.removeprefix("truepairs").replace("_", "."))


def _ratio_label(group: str) -> str:
    return f"{_ratio(group):.0%}"



def summarize_by_truepairs(df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """
    Calculate descriptive statistics for each metric by truepairs.
    """

    stats_list = []

    for metric in metrics:
        tmp = (
            df.groupby("truepairs")[metric]
            .describe(percentiles=[0.25, 0.5, 0.75])
            .reset_index()
        )

        tmp["metric"] = metric

        # Reorder columns for readability
        cols = ["truepairs", "metric"] + [
            c for c in tmp.columns if c not in {"truepairs", "metric"}
        ]
        tmp = tmp[cols]

        stats_list.append(tmp)

    stats_df = pd.concat(stats_list, axis=0, ignore_index=True)

    return stats_df


def plot_boxplot_by_truepairs(
    df: pd.DataFrame,
    metric: str,
    output_dir: Path,
) -> None:
    """
    Draw a boxplot of one metric grouped by truepairs.
    """

    plot_df = df[["truepairs", metric]].dropna().copy()

    if plot_df.empty:
        print(f"SKIP: no valid values for {metric}")
        return

    groups = sorted(plot_df["truepairs"].unique(), key=_ratio)
    data = [
        plot_df.loc[plot_df["truepairs"] == truepairs, metric].values
        for truepairs in groups
    ]

    plt.figure(figsize=(7, 5))
    plt.boxplot(data, showmeans=True)
    plt.xticks(range(1, len(groups) + 1), [_ratio_label(group) for group in groups])
    plt.xlabel("True-pair ratio")
    plt.ylabel("Average precision (AP)" if metric == "auprc" else metric)
    plt.title("AP by truepairs (interpret relative to observed prevalence)"
              if metric == "auprc" else f"{metric} by truepairs")
    plt.xticks(rotation=45)
    plt.tight_layout()

    out_file = output_dir / f"{metric}_by_truepairs_boxplot.png"
    plt.savefig(out_file, dpi=300)
    plt.close()

    print(f"Saved: {out_file}")


def plot_mean_sd_by_truepairs(
    df: pd.DataFrame,
    metrics: list[str],
    output_dir: Path,
) -> None:
    """
    Draw mean ± SD line plots for all metrics by truepairs.
    """

    summary = (
        df.groupby("truepairs")[metrics]
        .agg(["mean", "std", "count"])
        .reset_index()
    )

    summary = summary.iloc[sorted(range(len(summary)), key=lambda i: _ratio(summary.iloc[i][("truepairs", "")]))]
    groups = summary[("truepairs", "")].tolist()
    x = list(range(len(groups)))

    plt.figure(figsize=(8, 5))

    for metric in metrics:
        means = summary[(metric, "mean")].astype(float).values
        sds = summary[(metric, "std")].astype(float).values

        plt.errorbar(
            x,
            means,
            yerr=sds,
            marker="o",
            capsize=4,
            label=metric,
        )

    plt.xticks(x, [_ratio_label(group) for group in groups], rotation=45)
    plt.xlabel("True-pair ratio")
    plt.ylabel("Metric value")
    plt.title("Mean ± SD by truepairs")
    plt.legend()
    plt.tight_layout()

    out_file = output_dir / "metrics_by_truepairs_mean_sd.png"
    plt.savefig(out_file, dpi=300)
    plt.close()

    print(f"Saved: {out_file}")


def add_ap_baseline_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Compare AP with prevalence on the same scored rows, before aggregation."""
    df = df.copy()
    rate = pd.to_numeric(df["positive_rate_eval_score"], errors="coerce")
    ap = pd.to_numeric(df["auprc"], errors="coerce")
    valid = np.isfinite(rate) & np.isfinite(ap) & rate.gt(0) & rate.lt(1) & ap.between(0, 1)
    df["positive_rate_eval_score"] = rate.where(rate.between(0, 1))
    df["ap_lift"] = (ap / rate.where(valid)).where(valid)
    return df


def plot_ap_baseline_comparison(df: pd.DataFrame, output_dir: Path) -> None:
    """Show each run's AP against its own prevalence, plus within-run AP lift."""
    paired = df.dropna(subset=["ap_lift"]).copy()
    if paired.empty:
        print("SKIP: no valid AP/prevalence pairs with 0 < prevalence < 1")
        return
    groups = sorted(paired["truepairs"].unique(), key=_ratio)
    fig, (ax, lift_ax) = plt.subplots(1, 2, figsize=(12, 5))
    colors = plt.get_cmap("tab10")
    for i, group in enumerate(groups):
        rows = paired[paired["truepairs"] == group]
        ax.scatter(rows["positive_rate_eval_score"], rows["auprc"],
                   color=colors(i), alpha=0.65, label=f"{_ratio_label(group)} (n={len(rows)})")
    ax.plot([0, 1], [0, 1], "k--", label="AP = prevalence (approx. random baseline)")
    ax.set(xlabel="Observed positive rate on AP evaluation rows",
           ylabel="Average precision (AP)", title="Each point is one evaluation run",
           xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=8)
    lift_ax.boxplot([paired.loc[paired["truepairs"] == group, "ap_lift"] for group in groups],
                    showmeans=True)
    lift_ax.set_xticks(range(1, len(groups) + 1), [_ratio_label(group) for group in groups])
    lift_ax.axhline(1, color="black", linestyle="--", label="Approx. random baseline = 1")
    lift_ax.set(xlabel="True-pair ratio", ylabel="AP / observed positive rate",
                title="Lift computed per run, then summarized")
    lift_ax.legend(fontsize=8)
    for axis in (ax, lift_ax):
        axis.grid(alpha=0.2)
    fig.text(0.5, 0.015,
             "Prevalence is an approximate random-ranking reference. Lift depends on prevalence; "
             "it does not remove differences in task difficulty.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out_file = output_dir / "ap_vs_positive_rate_and_lift.png"
    fig.savefig(out_file, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_file}")


def plot_precision_at_k(df: pd.DataFrame, columns: list[str], output_dir: Path) -> None:
    """Plot each P@K with prevalence from exactly the runs included in its box."""
    for column in columns:
        k = int(column.removeprefix("precision_at_"))
        values = pd.to_numeric(df[column], errors="coerce")
        valid = df.loc[np.isfinite(values) & values.between(0, 1)].copy()
        valid[column] = values.loc[valid.index]
        if valid.empty:
            print(f"SKIP: no valid values for {column}")
            continue
        groups = sorted(valid["truepairs"].unique(), key=_ratio)
        fig, ax = plt.subplots(figsize=(8, 5))
        data = [valid.loc[valid["truepairs"] == group, column] for group in groups]
        ax.boxplot(data, showmeans=True)
        labels = [f"{_ratio_label(group)}\n(n={len(values)})"
                  for group, values in zip(groups, data)]
        ax.set_xticks(range(1, len(groups) + 1), labels)
        baseline_shown = False
        if "positive_rate_eval_score" in valid.columns:
            for i, group in enumerate(groups, start=1):
                rates = pd.to_numeric(
                    valid.loc[valid["truepairs"] == group, "positive_rate_eval_score"],
                    errors="coerce")
                rates = rates[np.isfinite(rates) & rates.between(0, 1)]
                if len(rates):
                    ax.scatter([i] * len(rates), rates, color="tab:orange", marker="_",
                               alpha=0.5, zorder=3,
                               label="Observed positive rate (random-selection baseline)"
                               if not baseline_shown else None)
                    baseline_shown = True
            if baseline_shown:
                ax.legend(fontsize=8, loc="best")
        ax.set(xlabel="True-pair ratio", ylabel=f"Precision@{k}",
               title=f"Correct matches among the top {k} scored candidates",
               ylim=(-0.03, 1.03))
        ax.grid(axis="y", alpha=0.2)
        fig.text(0.5, 0.015,
                 "Boxes summarize evaluation runs; n counts runs with at least K scored rows. "
                 "Orange marks show each run's positive rate.", ha="center", fontsize=8)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        out_file = output_dir / f"{column}_by_truepairs_boxplot.png"
        fig.savefig(out_file, dpi=300)
        plt.close(fig)
        print(f"Saved: {out_file}")


def main() -> None:
    """
    Summarize and visualize evaluation metrics by truepairs.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Calculate descriptive statistics and generate plots for "
            "accuracy_top_pi, roc_auc, and auprc by truepairs."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Input evaluation_summary.csv file (default: discover output/*/evaluation_summary.csv).",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory override for one input (default: evaluation_summary_plots/<input subdirectory>).",
    )

    parser.add_argument(
        "--stats-output",
        type=str,
        default="evaluation_summary_by_truepairs_stats.csv",
        help="Output CSV filename for descriptive statistics.",
    )

    args = parser.parse_args()

    inputs = ([args.input] if args.input is not None else
              sorted((BASE_DIR / "output").glob("*/evaluation_summary.csv")))
    if not inputs:
        parser.error("No evaluation summaries found in output/*/evaluation_summary.csv.")
    if args.output_dir is not None and len(inputs) != 1:
        parser.error("--output-dir requires a single input; select one with --input.")

    for input_path in inputs:
        output_dir = args.output_dir
        if output_dir is None:
            try:
                subdirectory = input_path.resolve().parent.relative_to(BASE_DIR / "output")
            except ValueError:
                subdirectory = Path(input_path.resolve().parent.name)
            output_dir = BASE_DIR / "evaluation_summary_plots" / subdirectory
        summarize_input(argparse.Namespace(
            input=input_path, output_dir=output_dir, stats_output=args.stats_output,
        ))


def summarize_input(args: argparse.Namespace) -> None:
    metrics = ["accuracy_top_pi", "roc_auc", "auprc"]

    if not args.input.exists():
        raise FileNotFoundError(
            f"Evaluation summary does not exist: {args.input}. "
            "Prepare an evaluated summary CSV and pass its path with --input. "
            "Raw matching CSVs cannot be used as an evaluation summary."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input)

    # Check required columns
    required_cols = {"label_file", "prediction_file"} | set(metrics)
    missing_cols = required_cols - set(df.columns)

    if missing_cols:
        raise ValueError(f"Missing columns in input file: {sorted(missing_cols)}")

    # Extract truepairs ID from label_file first, then prediction_file if needed
    df["truepairs"] = df["label_file"].apply(extract_truepairs_id)
    df.loc[df["truepairs"].isna(), "truepairs"] = (
        df.loc[df["truepairs"].isna(), "prediction_file"].apply(extract_truepairs_id)
    )

    missing_groups = df["truepairs"].isna()
    if missing_groups.any():
        print(f"Warning: skipping {int(missing_groups.sum())} rows without a truepairs ratio.")
    df = df.dropna(subset=["truepairs"]).copy()

    if df.empty:
        raise ValueError("No truepairs information could be extracted from the input file.")

    # Convert metric columns to numeric
    for metric in metrics:
        df[metric] = pd.to_numeric(df[metric], errors="coerce")

    # Sort truepairs order numerically
    df["truepairs_num"] = df["truepairs"].map(_ratio)
    df = df.sort_values(["truepairs_num", "label_file"])

    # Save descriptive statistics
    precision_columns = sorted(
        [column for column in df.columns if re.fullmatch(r"precision_at_[1-9]\d*", column)],
        key=lambda column: int(column.removeprefix("precision_at_")),
    )
    for column in precision_columns:
        values = pd.to_numeric(df[column], errors="coerce")
        df[column] = values.where(np.isfinite(values) & values.between(0, 1))
    if precision_columns:
        plot_precision_at_k(df, precision_columns, args.output_dir)
    else:
        print("Warning: no precision_at_* columns; rerun evaluation to enable Precision@K plots.")

    baseline_metrics = []
    if "positive_rate_eval_score" in df.columns:
        df = add_ap_baseline_metrics(df)
        baseline_metrics = ["positive_rate_eval_score", "ap_lift"]
        df[["label_file", "prediction_file", "truepairs", "auprc",
            "positive_rate_eval_score", "ap_lift"]].to_csv(
                args.output_dir / "ap_baseline_comparison.csv", index=False)
        plot_ap_baseline_comparison(df, args.output_dir)
    else:
        print("Warning: positive_rate_eval_score is missing; rerun evaluation to enable AP baseline plots.")
    stats_df = summarize_by_truepairs(df, metrics + baseline_metrics + precision_columns)

    stats_output_path = args.output_dir / args.stats_output
    stats_df.to_csv(stats_output_path, index=False)

    print(f"Saved descriptive statistics: {stats_output_path}")

    # Print compact summary to console
    print("\nDescriptive statistics by truepairs:")
    print(stats_df)

    # Draw one boxplot per metric
    for metric in metrics:
        plot_boxplot_by_truepairs(
            df=df,
            metric=metric,
            output_dir=args.output_dir,
        )

    # Draw mean ± SD plot for all metrics
    plot_mean_sd_by_truepairs(
        df=df,
        metrics=metrics,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
