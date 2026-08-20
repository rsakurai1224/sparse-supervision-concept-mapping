#!/usr/bin/env python3

from pathlib import Path
import argparse
import re

import pandas as pd
import matplotlib.pyplot as plt


def extract_pattern_id(path_text: str) -> str | None:
    """
    Extract pattern ID such as pattern0, pattern1, ..., pattern4 from a file path.
    """

    if pd.isna(path_text):
        return None

    match = re.search(r"pattern(\d+)", str(path_text))

    if match is None:
        return None

    return f"pattern{match.group(1)}"


def summarize_by_pattern(df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """
    Calculate descriptive statistics for each metric by pattern.
    """

    stats_list = []

    for metric in metrics:
        tmp = (
            df.groupby("pattern")[metric]
            .describe(percentiles=[0.25, 0.5, 0.75])
            .reset_index()
        )

        tmp["metric"] = metric

        # Reorder columns for readability
        cols = ["pattern", "metric"] + [
            c for c in tmp.columns if c not in {"pattern", "metric"}
        ]
        tmp = tmp[cols]

        stats_list.append(tmp)

    stats_df = pd.concat(stats_list, axis=0, ignore_index=True)

    return stats_df


def plot_boxplot_by_pattern(
    df: pd.DataFrame,
    metric: str,
    output_dir: Path,
) -> None:
    """
    Draw a boxplot of one metric grouped by pattern.
    """

    plot_df = df[["pattern", metric]].dropna().copy()

    if plot_df.empty:
        print(f"SKIP: no valid values for {metric}")
        return

    patterns = sorted(plot_df["pattern"].unique(), key=lambda x: int(x.replace("pattern", "")))
    data = [
        plot_df.loc[plot_df["pattern"] == pattern, metric].values
        for pattern in patterns
    ]

    plt.figure(figsize=(7, 5))
    plt.boxplot(data, labels=patterns, showmeans=True)
    plt.xlabel("Pattern")
    plt.ylabel(metric)
    plt.title(f"{metric} by pattern")
    plt.xticks(rotation=45)
    plt.tight_layout()

    out_file = output_dir / f"{metric}_by_pattern_boxplot.png"
    plt.savefig(out_file, dpi=300)
    plt.close()

    print(f"Saved: {out_file}")


def plot_mean_sd_by_pattern(
    df: pd.DataFrame,
    metrics: list[str],
    output_dir: Path,
) -> None:
    """
    Draw mean ± SD line plots for all metrics by pattern.
    """

    summary = (
        df.groupby("pattern")[metrics]
        .agg(["mean", "std", "count"])
        .reset_index()
    )

    patterns = summary["pattern"].tolist()
    x = list(range(len(patterns)))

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

    plt.xticks(x, patterns, rotation=45)
    plt.xlabel("Pattern")
    plt.ylabel("Metric value")
    plt.title("Mean ± SD by pattern")
    plt.legend()
    plt.tight_layout()

    out_file = output_dir / "metrics_by_pattern_mean_sd.png"
    plt.savefig(out_file, dpi=300)
    plt.close()

    print(f"Saved: {out_file}")


def main() -> None:
    """
    Summarize and visualize evaluation metrics by pattern.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Calculate descriptive statistics and generate plots for "
            "accuracy_top_pi, roc_auc, and auprc by pattern."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("evaluation_summary.csv"),
        help="Input evaluation_summary.csv file.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evaluation_summary_plots"),
        help="Output directory for summary statistics and plots.",
    )

    parser.add_argument(
        "--stats-output",
        type=str,
        default="evaluation_summary_by_pattern_stats.csv",
        help="Output CSV filename for descriptive statistics.",
    )

    args = parser.parse_args()

    metrics = ["accuracy_top_pi", "roc_auc", "auprc"]

    if not args.input.exists():
        raise FileNotFoundError(f"Input file does not exist: {args.input}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input)

    # Check required columns
    required_cols = {"label_file", "prediction_file"} | set(metrics)
    missing_cols = required_cols - set(df.columns)

    if missing_cols:
        raise ValueError(f"Missing columns in input file: {sorted(missing_cols)}")

    # Extract pattern ID from label_file first, then prediction_file if needed
    df["pattern"] = df["label_file"].apply(extract_pattern_id)
    df.loc[df["pattern"].isna(), "pattern"] = (
        df.loc[df["pattern"].isna(), "prediction_file"].apply(extract_pattern_id)
    )

    df = df.dropna(subset=["pattern"]).copy()

    if df.empty:
        raise ValueError("No pattern information could be extracted from the input file.")

    # Convert metric columns to numeric
    for metric in metrics:
        df[metric] = pd.to_numeric(df[metric], errors="coerce")

    # Sort pattern order numerically
    df["pattern_num"] = df["pattern"].str.replace("pattern", "", regex=False).astype(int)
    df = df.sort_values(["pattern_num", "label_file"])

    # Save descriptive statistics
    stats_df = summarize_by_pattern(df, metrics)

    stats_output_path = args.output_dir / args.stats_output
    stats_df.to_csv(stats_output_path, index=False)

    print(f"Saved descriptive statistics: {stats_output_path}")

    # Print compact summary to console
    print("\nDescriptive statistics by pattern:")
    print(stats_df)

    # Draw one boxplot per metric
    for metric in metrics:
        plot_boxplot_by_pattern(
            df=df,
            metric=metric,
            output_dir=args.output_dir,
        )

    # Draw mean ± SD plot for all metrics
    plot_mean_sd_by_pattern(
        df=df,
        metrics=metrics,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()