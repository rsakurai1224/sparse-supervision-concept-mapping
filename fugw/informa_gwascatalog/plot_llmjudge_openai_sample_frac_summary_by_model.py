#!/usr/bin/env python3
"""
Plot sample-fraction evaluation summaries separately for each model.

Supported model names:
    openai, bgem3dense, umlsbert, clinicalbert, clinicalmodernbert, 
    modernbert, modernbertST1, modernbertST2, BCmodernbertST

The model name is detected from, in order:
  1. --model-col (if supplied)
  2. model / model_name / embedding_model / result columns
  3. relative_path / csv_file / filename / source_file text

The common result labels are mapped as follows:
    result1 -> BCmodernbertST
    result2 -> bgem3dense
    result3 -> clinicalbert
    result4 -> clinicalmodernbert
    result5 -> modernbert
    result6 -> modernbertST1
    result7 -> modernbertST2
    result8 -> openai
    result9 -> umlsbert

For each metric, this script creates:
  1. A comparison plot containing one mean +/- SD curve per model.
  2. A separate mean +/- SD plot for each model.
  3. Optional grouped plots within each model, e.g. by alpha/rho/epsilon.
  4. A long-format aggregate CSV including the model column.

Example:
    python3 plot_llmjudge_openai_sample_frac_summary_by_model.py

    python3 plot_llmjudge_openai_sample_frac_summary_by_model.py \
      --input-csv llmjudge_openai_sample_frac_sweep/llmjudge_openai_prediction_summary_all_sample_fracs.csv \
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

DEFAULT_MODELS = ["openai", "bgem3dense", "umlsbert", 
    "BCbert", "clinicalbert", "clinicalmodernbert", 
    "BCmodernbert",
    "modernbertST1", "modernbertST2", "BCmodernbertST"]

DEFAULT_METRICS = [
    "roc_auc",
    "auprc",
    "predicted_positive_rate",
    "truth_positive_rate",
    "prob_mean",
    "prob_median",
    "n_eval",
]

RESULT_TO_MODEL = {
    "result1": "BCmodernbertST",
    "result2": "bgem3dense",
    "result3": "clinicalbert", # 'clinicalbert' to 'BCbert'
    "result4": "clinicalmodernbert", # exclude due to the mistake to use the same as results5's model
    "result5": "modernbert", # 'modernbert' to 'BCmodernbert'
    "result6": "modernbertST1",
    "result7": "modernbertST2",
    "result8": "openai",
    "result9": "umlsbert",
}

MODEL_ALIASES = {
    "gpt": "openai",
    "bge-m3-dense": "bgem3dense",
    "bge_m3_dense": "bgem3dense",
    "bge m3 dense": "bgem3dense",
    "umls-bert": "umlsbert",
    "umls_bert": "umlsbert",
}

MODEL_SOURCE_COLUMNS = [
    "model",
    "model_name",
    "embedding_model",
    "result",
    "relative_path",
    "csv_file",
    "filename",
    "source_file",
]


def safe_filename(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text))
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "plot"


def numeric_columns(df: pd.DataFrame, cols: Iterable[str]) -> list[str]:
    out: list[str] = []
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            if df[col].notna().any():
                out.append(col)
    return out


def normalize_model_name(value: object) -> str | None:
    if pd.isna(value):
        return None

    text = str(value).strip().lower()
    if not text:
        return None

    # Exact result labels first.
    if text in RESULT_TO_MODEL:
        return RESULT_TO_MODEL[text]

    # Exact aliases.
    if text in MODEL_ALIASES:
        return MODEL_ALIASES[text]

    # Search inside paths or longer labels.
    normalized = re.sub(r"[^a-z0-9]+", " ", text).strip()
    compact = normalized.replace(" ", "")
    #print(compact)

    for result_name, model_name in RESULT_TO_MODEL.items():
        if re.search(rf"(?<![a-z0-9]){re.escape(result_name)}(?![a-z0-9])", text):
            return model_name

    if "bcmodernbertst" in compact:
        return "BCmodernbertST"

    if "modernbertst1" in compact:
        return "modernbertST1"

    if "modernbertst2" in compact:
        return "modernbertST2"

    if "bgem3dense" in compact or "bgem3" in compact:
        return "bgem3dense"

    if "umlsbert" in compact:
        return "umlsbert"

    if "clinicalmodernbert" in compact:
        return None #"clinicalmodernbert"

    if "clinicalbert" in compact:
        return "BCbert"

    if "modernbert" in compact:
        return "BCmodernbert"

    if "openai" in compact or re.search(r"\bgpt(?:[-_ ]?\d+)?\b", text):
        return "openai"

    return None


def add_model_column(
    df: pd.DataFrame,
    explicit_model_col: str | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Create a canonical ``model`` column and report columns used."""
    out = df.copy()

    candidates: list[str] = []
    if explicit_model_col is not None:
        if explicit_model_col not in out.columns:
            raise ValueError(
                f"--model-col {explicit_model_col!r} is not present in the input CSV."
            )
        candidates.append(explicit_model_col)

    candidates.extend(c for c in MODEL_SOURCE_COLUMNS if c in out.columns)
    candidates = list(dict.fromkeys(candidates))

    if not candidates:
        raise ValueError(
            "Could not determine model names. Add a model/model_name/result/path column "
            "or specify --model-col."
        )

    detected = pd.Series(pd.NA, index=out.index, dtype="object")
    used_columns: list[str] = []

    for col in candidates:
        parsed = out[col].map(normalize_model_name)
        fill_mask = detected.isna() & parsed.notna()
        if fill_mask.any():
            detected.loc[fill_mask] = parsed.loc[fill_mask]
            used_columns.append(col)

    out["model"] = detected
    return out, used_columns


def aggregate_metric(
    df: pd.DataFrame,
    metric: str,
    group_cols: list[str] | None = None,
) -> pd.DataFrame:
    group_cols = [] if group_cols is None else list(group_cols)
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
        .rename(
            columns={
                "count": "n",
                "mean": f"{metric}_mean",
                "std": f"{metric}_sd",
                "median": f"{metric}_median",
                "min": f"{metric}_min",
                "max": f"{metric}_max",
            }
        )
    )
    agg[f"{metric}_sd"] = agg[f"{metric}_sd"].fillna(0.0)
    return agg.sort_values(by)


def plot_metric_models(
    agg: pd.DataFrame,
    metric: str,
    out_path: Path,
) -> None:
    """Plot model-specific aggregated curves together for direct comparison."""
    if agg.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for model, g in agg.groupby("model", sort=False):
        g = g.sort_values("sample_frac")
        x = g["sample_frac"].to_numpy(dtype=float)
        y = g[f"{metric}_mean"].to_numpy(dtype=float)
        sd = g[f"{metric}_sd"].to_numpy(dtype=float)
        ax.plot(x, y, marker="o", label=str(model))
        ax.fill_between(x, y - sd, y + sd, alpha=0.15)

    ax.set_xlabel("Sample fraction")
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} vs sample fraction by model")
    ax.set_xticks(sorted(agg["sample_frac"].unique()))
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(title="Model")
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_metric_single_model(
    agg: pd.DataFrame,
    metric: str,
    model: str,
    out_path: Path,
) -> None:
    if agg.empty:
        return

    g = agg.sort_values("sample_frac")
    x = g["sample_frac"].to_numpy(dtype=float)
    y = g[f"{metric}_mean"].to_numpy(dtype=float)
    sd = g[f"{metric}_sd"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(x, y, marker="o", label="Mean")
    ax.fill_between(x, y - sd, y + sd, alpha=0.2, label="Mean +/- SD")
    ax.set_xlabel("Sample fraction")
    ax.set_ylabel(metric)
    ax.set_title(f"{model}: {metric} vs sample fraction")
    ax.set_xticks(sorted(g["sample_frac"].unique()))
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend()
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_metric_grouped_within_model(
    agg: pd.DataFrame,
    metric: str,
    model: str,
    group_col: str,
    out_path: Path,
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
    ax.set_title(f"{model}: {metric} by {group_col}")
    ax.set_xticks(sorted(agg["sample_frac"].unique()))
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate and plot sample-fraction metrics separately by model."
    )
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Default: <input CSV parent>/figures_by_model",
    )
    parser.add_argument("--metrics", nargs="+", default=DEFAULT_METRICS)
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="Canonical model names to retain.",
    )
    parser.add_argument(
        "--model-col",
        default=None,
        help="Explicit input column containing model/result names.",
    )
    parser.add_argument(
        "--group-cols",
        nargs="*",
        default=[],
        help="Optional grouping columns within each model, e.g. alpha rho epsilon.",
    )
    parser.add_argument(
        "--agg-csv",
        type=Path,
        default=None,
        help="Default: <out-dir>/sample_frac_metric_aggregates_by_model.csv",
    )
    parser.add_argument(
        "--keep-unknown-models",
        action="store_true",
        help="Keep rows whose model could not be recognized as model='unknown'.",
    )
    args = parser.parse_args()

    if not args.input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {args.input_csv}")

    out_dir = args.out_dir or args.input_csv.parent / "figures_by_model"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input_csv)
    if "sample_frac" not in df.columns:
        raise ValueError("Input CSV must contain a sample_frac column.")

    df, model_source_cols = add_model_column(df, args.model_col)
    unknown_count = int(df["model"].isna().sum())

    if args.keep_unknown_models:
        df["model"] = df["model"].fillna("unknown")
    else:
        df = df.dropna(subset=["model"]).copy()

    requested_models = [normalize_model_name(x) or str(x).strip().lower() for x in args.models]
    requested_models = list(dict.fromkeys(requested_models))
    df = df[df["model"].isin(requested_models)].copy()

    df["sample_frac"] = pd.to_numeric(df["sample_frac"], errors="coerce")
    df = df.dropna(subset=["sample_frac"])

    metrics = numeric_columns(df, args.metrics)
    if not metrics:
        raise ValueError(
            "None of the requested metrics were found as numeric columns. "
            f"Requested: {args.metrics}"
        )

    group_cols = [c for c in args.group_cols if c in df.columns and c != "model"]
    for col in args.group_cols:
        if col not in df.columns:
            print(f"[Warning] group column not found and skipped: {col}")
    
    present_models = [m for m in requested_models if (df["model"] == m).any()]
    if args.keep_unknown_models and (df["model"] == "unknown").any():
        present_models.append("unknown")

    if not present_models:
        raise ValueError(
            "No rows matched the requested models. "
            f"Requested={requested_models}; detected={sorted(df['model'].dropna().unique())}"
        )

    print(f"Input: {args.input_csv}")
    print(f"Rows retained: {len(df)}")
    print(f"Model source columns used: {model_source_cols}")
    print(f"Unrecognized model rows before filtering: {unknown_count}")
    print(f"Models: {present_models}")
    print(f"Metrics: {metrics}")
    print(f"Group columns within model: {group_cols}")
    print(f"Output directory: {out_dir}")

    aggregate_frames: list[pd.DataFrame] = []

    for metric in metrics:
        model_agg = aggregate_metric(df, metric, group_cols=["model"])
        if model_agg.empty:
            print(f"[Skip] No valid values for metric: {metric}")
            continue

        comparison_path = out_dir / f"{safe_filename(metric)}_vs_sample_frac_by_model.png"
        plot_metric_models(model_agg, metric, comparison_path)
        print(f"[Saved] {comparison_path}")

        comparison_summary = model_agg.copy()
        comparison_summary.insert(0, "metric", metric)
        comparison_summary.insert(1, "aggregation", "by_model")
        aggregate_frames.append(comparison_summary)

        for model in present_models:
            model_df = df[df["model"] == model].copy()
            single_agg = aggregate_metric(model_df, metric)
            if single_agg.empty:
                continue

            single_summary = single_agg.copy()
            single_summary.insert(0, "metric", metric)
            single_summary.insert(1, "aggregation", "model_overall")
            single_summary.insert(2, "model", model)
            aggregate_frames.append(single_summary)

            model_dir = out_dir / safe_filename(model)
            single_path = model_dir / f"{safe_filename(metric)}_vs_sample_frac_mean_sd.png"
            plot_metric_single_model(single_agg, metric, model, single_path)
            print(f"[Saved] {single_path}")

            for group_col in group_cols:
                grouped_agg = aggregate_metric(model_df, metric, group_cols=[group_col])
                if grouped_agg.empty:
                    continue

                grouped_summary = grouped_agg.copy()
                grouped_summary.insert(0, "metric", metric)
                grouped_summary.insert(1, "aggregation", f"model_by_{group_col}")
                grouped_summary.insert(2, "model", model)
                aggregate_frames.append(grouped_summary)

                grouped_path = (
                    model_dir
                    / f"{safe_filename(metric)}_vs_sample_frac_by_{safe_filename(group_col)}.png"
                )
                plot_metric_grouped_within_model(
                    grouped_agg,
                    metric,
                    model,
                    group_col,
                    grouped_path,
                )
                print(f"[Saved] {grouped_path}")

    if aggregate_frames:
        agg_df = pd.concat(aggregate_frames, ignore_index=True, sort=False)
        agg_csv = args.agg_csv or out_dir / "sample_frac_metric_aggregates_by_model.csv"
        agg_csv.parent.mkdir(parents=True, exist_ok=True)
        agg_df.to_csv(agg_csv, index=False)
        print(f"[Saved] {agg_csv}")

    print("Done.")


if __name__ == "__main__":
    main()
