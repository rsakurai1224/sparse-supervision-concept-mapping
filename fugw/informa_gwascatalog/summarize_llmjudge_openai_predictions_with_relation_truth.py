#!/usr/bin/env python3
"""
Summarize *_llmjudge_openai_prediction.csv files using ground-truth labels
created from the corresponding *_llmjudge_openai.csv relation column.

Ground-truth label rule
-----------------------
relation == yes       -> 1
relation == possibly  -> 1
relation == possible  -> 1
relation == no        -> 0
other / missing       -> NA

This script does NOT rely on the label column inside *_prediction.csv.
Instead, for each prediction file:

    <base>_llmjudge_openai_prediction.csv

it looks for:

    <base>_llmjudge_openai.csv

and creates y_true from that file's relation column.

Then it aligns y_true with prediction rows using:
    1. index column if present in both files
    2. source_idx if present in both files
    3. row order fallback

Outputs
-------
1. File-level summary CSV
2. Optional row-level combined CSV

Example
-------
python3 summarize_llmjudge_openai_predictions_with_relation_truth.py \
  --root-dir output \
  --summary-csv output/llmjudge_openai_prediction_summary.csv

python3 summarize_llmjudge_openai_predictions_with_relation_truth.py \
  --root-dir output \
  --summary-csv output/llmjudge_openai_prediction_summary.csv \
  --combined-csv output/llmjudge_openai_prediction_combined.csv
"""

from __future__ import annotations

from pathlib import Path
import argparse
import re
import sys
from typing import Any

import numpy as np
import pandas as pd


PREDICTION_SUFFIXES = (
    "_llmjudge_openai_prediction.csv",
    "_llmjudge_openai_predictions.csv",
)

POSITIVE_RELATIONS = {"yes", "possibly", "possible"}
NEGATIVE_RELATIONS = {"no"}


def normalize_relation(value: Any) -> str:
    if pd.isna(value):
        return "missing"
    s = str(value).strip().lower()
    if s == "possible":
        return "possibly"
    if s in {"yes", "possibly", "no"}:
        return s
    if s in {"", "nan", "none", "null"}:
        return "missing"
    return "other"


def relation_to_truth_label(value: Any):
    s = normalize_relation(value)
    if s in {"yes", "possibly"}:
        return 1
    if s == "no":
        return 0
    return pd.NA


def prediction_to_judge_path(prediction_path: Path) -> Path:
    name = prediction_path.name
    for suffix in PREDICTION_SUFFIXES:
        if name.endswith(suffix):
            base = name[: -len(suffix)]
            return prediction_path.with_name(base + "_llmjudge_openai.csv")
    raise ValueError(f"Not a supported prediction filename: {prediction_path}")


def parse_params_from_path(path: Path) -> dict[str, Any]:
    pattern = re.compile(
        r"alpha(?P<alpha>[-+0-9.eE]+)"
        r"_rho(?P<rho>[-+0-9.eE]+)"
        r"_eps(?P<epsilon>[-+0-9.eE]+)"
    )

    for parent in [path.parent, *path.parents]:
        m = pattern.fullmatch(parent.name)
        if m:
            return {
                "alpha": float(m.group("alpha")),
                "rho": float(m.group("rho")),
                "epsilon": float(m.group("epsilon")),
                "param_dir": str(parent),
            }

    return {
        "alpha": np.nan,
        "rho": np.nan,
        "epsilon": np.nan,
        "param_dir": "",
    }


def is_prediction_file(path: Path) -> bool:
    name = path.name
    if not path.is_file():
        return False
    if not name.endswith(".csv"):
        return False
    return any(name.endswith(suffix) for suffix in PREDICTION_SUFFIXES)


def find_prediction_files(root_dir: Path, name_glob: str) -> list[Path]:
    files = [
        p
        for p in root_dir.rglob(name_glob)
        if is_prediction_file(p)
    ]
    return sorted(set(files))


def first_existing_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def to_numeric_series(df: pd.DataFrame, col: str | None) -> pd.Series | None:
    if col is None:
        return None
    return pd.to_numeric(df[col], errors="coerce")


def safe_quantile(x: pd.Series | np.ndarray, q: float) -> float:
    arr = pd.to_numeric(pd.Series(x), errors="coerce").dropna().to_numpy(dtype=float)
    if arr.size == 0:
        return np.nan
    return float(np.quantile(arr, q))


def safe_mean(x: pd.Series | np.ndarray) -> float:
    arr = pd.to_numeric(pd.Series(x), errors="coerce").dropna().to_numpy(dtype=float)
    if arr.size == 0:
        return np.nan
    return float(np.mean(arr))


def safe_std(x: pd.Series | np.ndarray) -> float:
    arr = pd.to_numeric(pd.Series(x), errors="coerce").dropna().to_numpy(dtype=float)
    if arr.size <= 1:
        return np.nan
    return float(np.std(arr, ddof=1))


def compute_auc_metrics(y_true: pd.Series, score: pd.Series) -> dict[str, Any]:
    out: dict[str, Any] = {
        "roc_auc": np.nan,
        "auprc": np.nan,
        "metric_error": "",
    }

    tmp = pd.DataFrame({
        "y": pd.to_numeric(y_true, errors="coerce"),
        "score": pd.to_numeric(score, errors="coerce"),
    }).dropna()

    out["n_eval"] = int(len(tmp))
    out["n_eval_positive"] = int((tmp["y"] == 1).sum()) if len(tmp) else 0
    out["n_eval_negative"] = int((tmp["y"] == 0).sum()) if len(tmp) else 0

    if tmp.empty:
        out["metric_error"] = "No rows with both truth label and prediction score."
        return out

    y = tmp["y"].astype(int).to_numpy()
    s = tmp["score"].astype(float).to_numpy()

    if len(np.unique(y)) < 2:
        out["metric_error"] = "Only one truth class is available; ROC AUC/AUPRC are undefined."
        return out

    try:
        from sklearn.metrics import roc_auc_score, average_precision_score
        out["roc_auc"] = float(roc_auc_score(y, s))
        out["auprc"] = float(average_precision_score(y, s))
    except Exception as exc:
        out["metric_error"] = f"{type(exc).__name__}: {exc}"

    return out


def align_truth_to_predictions(pred_df: pd.DataFrame, judge_df: pd.DataFrame) -> pd.DataFrame:
    """
    Return pred_df plus:
        truth_relation
        truth_relation_normalized
        truth_label

    Alignment priority:
        index -> source_idx -> row order
    """
    pred = pred_df.copy()
    judge = judge_df.copy()

    if "relation" not in judge.columns:
        raise ValueError("Corresponding *_llmjudge_openai.csv has no relation column.")

    judge["truth_relation"] = judge["relation"]
    judge["truth_relation_normalized"] = judge["truth_relation"].map(normalize_relation)
    judge["truth_label"] = judge["truth_relation"].map(relation_to_truth_label).astype("Int64")

    if "index" in pred.columns and "index" in judge.columns:
        truth = judge[["index", "truth_relation", "truth_relation_normalized", "truth_label"]].copy()
        truth = truth.drop_duplicates(subset=["index"], keep="first")
        out = pred.merge(truth, on="index", how="left", validate="m:1")
        out["_truth_alignment"] = "index"
        return out

    if "source_idx" in pred.columns and "source_idx" in judge.columns:
        truth = judge[["source_idx", "truth_relation", "truth_relation_normalized", "truth_label"]].copy()
        truth = truth.drop_duplicates(subset=["source_idx"], keep="first")
        out = pred.merge(truth, on="source_idx", how="left", validate="m:1")
        out["_truth_alignment"] = "source_idx"
        return out

    if len(pred) != len(judge):
        raise ValueError(
            "Cannot align prediction and judge files: no common index/source_idx column "
            f"and row counts differ ({len(pred)} vs {len(judge)})."
        )

    out = pred.copy()
    out["truth_relation"] = judge["truth_relation"].to_numpy()
    out["truth_relation_normalized"] = judge["truth_relation_normalized"].to_numpy()
    out["truth_label"] = judge["truth_label"].to_numpy()
    out["_truth_alignment"] = "row_order"
    return out


def summarize_one_file(path: Path, root_dir: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    pred_df = pd.read_csv(path)
    judge_path = prediction_to_judge_path(path)

    if not judge_path.exists():
        raise FileNotFoundError(f"Corresponding judge CSV not found: {judge_path}")

    judge_df = pd.read_csv(judge_path)
    aligned = align_truth_to_predictions(pred_df, judge_df)

    rel_path = str(path.relative_to(root_dir)) if path.is_relative_to(root_dir) else str(path)
    params = parse_params_from_path(path)

    prob_col = first_existing_column(
        aligned,
        [
            "calibrated_pred_prob",
            "pred_prob",
            "predicted_prob",
            "prediction_prob",
            "prob",
            "score",
        ],
    )
    pred_col = first_existing_column(
        aligned,
        [
            "predicted_label_top_pi",
            "predicted_label",
            "prediction",
            "pred_label",
        ],
    )
    index_col = first_existing_column(aligned, ["index", "row_index", "source_idx"])

    truth_label = pd.to_numeric(aligned["truth_label"], errors="coerce")
    prob = to_numeric_series(aligned, prob_col)
    pred = to_numeric_series(aligned, pred_col)

    truth_counts = aligned["truth_relation_normalized"].value_counts(dropna=False)

    summary: dict[str, Any] = {
        "prediction_csv": str(path),
        "judge_csv": str(judge_path),
        "relative_path": rel_path,
        "filename": path.name,
        "parent_dir": str(path.parent),
        **params,
        "n_rows": int(len(aligned)),
        "alignment": str(aligned["_truth_alignment"].iloc[0]) if len(aligned) else "",
        "prob_col": prob_col or "",
        "pred_col": pred_col or "",
        "n_truth_labeled": int(truth_label.notna().sum()),
        "n_truth_unlabeled": int(truth_label.isna().sum()),
        "n_truth_positive": int((truth_label == 1).sum()),
        "n_truth_negative": int((truth_label == 0).sum()),
        "truth_positive_rate": safe_mean(truth_label),
        "truth_relation_yes": int(truth_counts.get("yes", 0)),
        "truth_relation_possibly": int(truth_counts.get("possibly", 0)),
        "truth_relation_no": int(truth_counts.get("no", 0)),
        "truth_relation_missing": int(truth_counts.get("missing", 0)),
        "truth_relation_other": int(truth_counts.get("other", 0)),
    }

    if pred is not None:
        summary.update({
            "n_predicted_positive": int((pred == 1).sum(skipna=True)),
            "n_predicted_negative": int((pred == 0).sum(skipna=True)),
            "predicted_positive_rate": safe_mean(pred),
        })
    else:
        summary.update({
            "n_predicted_positive": np.nan,
            "n_predicted_negative": np.nan,
            "predicted_positive_rate": np.nan,
        })

    if prob is not None:
        summary.update({
            "prob_count": int(prob.notna().sum()),
            "prob_mean": safe_mean(prob),
            "prob_std": safe_std(prob),
            "prob_min": safe_quantile(prob, 0.0),
            "prob_q05": safe_quantile(prob, 0.05),
            "prob_q25": safe_quantile(prob, 0.25),
            "prob_median": safe_quantile(prob, 0.50),
            "prob_q75": safe_quantile(prob, 0.75),
            "prob_q95": safe_quantile(prob, 0.95),
            "prob_max": safe_quantile(prob, 1.0),
        })
        summary.update(compute_auc_metrics(truth_label, prob))
    else:
        summary.update({
            "prob_count": np.nan,
            "prob_mean": np.nan,
            "prob_std": np.nan,
            "prob_min": np.nan,
            "prob_q05": np.nan,
            "prob_q25": np.nan,
            "prob_median": np.nan,
            "prob_q75": np.nan,
            "prob_q95": np.nan,
            "prob_max": np.nan,
            "roc_auc": np.nan,
            "auprc": np.nan,
            "n_eval": 0,
            "n_eval_positive": 0,
            "n_eval_negative": 0,
            "metric_error": "No probability/score column found.",
        })

    combined = pd.DataFrame()
    combined["prediction_csv"] = str(path)
    combined["judge_csv"] = str(judge_path)
    combined["relative_path"] = rel_path
    combined["filename"] = path.name
    combined["alpha"] = summary["alpha"]
    combined["rho"] = summary["rho"]
    combined["epsilon"] = summary["epsilon"]
    combined["alignment"] = summary["alignment"]

    if index_col is not None:
        combined["index"] = aligned[index_col]
    else:
        combined["index"] = np.arange(len(aligned))

    for col in ["source_idx", "target_idx", "source_label", "target_label"]:
        if col in aligned.columns:
            combined[col] = aligned[col]

    combined["truth_relation"] = aligned["truth_relation"]
    combined["truth_relation_normalized"] = aligned["truth_relation_normalized"]
    combined["truth_label"] = truth_label

    if prob_col is not None:
        combined["pred_prob"] = prob
    if pred_col is not None:
        combined["predicted_label"] = pred

    return summary, combined


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize *_llmjudge_openai_prediction.csv using truth labels "
            "created from the corresponding *_llmjudge_openai.csv relation column."
        )
    )
    parser.add_argument(
        "--root-dir",
        type=Path,
        default=Path("output"),
        help="Root directory to search recursively. Default: output",
    )
    parser.add_argument(
        "--name-glob",
        type=str,
        default="*_llmjudge_openai_prediction.csv",
        help="Glob pattern for prediction files. Default: *_llmjudge_openai_prediction.csv",
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=None,
        help=(
            "Output summary CSV path. "
            "Default: <root-dir>/llmjudge_openai_prediction_summary_with_relation_truth.csv"
        ),
    )
    parser.add_argument(
        "--combined-csv",
        type=Path,
        default=None,
        help=(
            "Optional row-level combined CSV path. "
            "If omitted, only file-level summary is written."
        ),
    )

    args = parser.parse_args()

    root_dir = args.root_dir
    if not root_dir.exists():
        raise FileNotFoundError(f"Root directory does not exist: {root_dir}")

    summary_csv = args.summary_csv
    if summary_csv is None:
        summary_csv = root_dir / "llmjudge_openai_prediction_summary_with_relation_truth.csv"

    prediction_files = find_prediction_files(root_dir, args.name_glob)

    if not prediction_files:
        print(f"No prediction files found under {root_dir} with name_glob={args.name_glob}")
        return

    print(f"Found {len(prediction_files)} prediction files.")

    summary_records = []
    combined_frames = []
    failed_records = []

    for path in prediction_files:
        try:
            summary, combined = summarize_one_file(path, root_dir=root_dir)
            summary_records.append(summary)
            if args.combined_csv is not None:
                combined_frames.append(combined)
            print(f"[OK] {path}")
        except Exception as exc:
            failed_records.append({
                "prediction_csv": str(path),
                "relative_path": str(path.relative_to(root_dir)) if path.is_relative_to(root_dir) else str(path),
                "filename": path.name,
                "parent_dir": str(path.parent),
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            })
            print(f"[FAILED] {path}: {type(exc).__name__}: {exc}", file=sys.stderr)

    all_summary = pd.DataFrame(summary_records + failed_records)

    sort_cols = [c for c in ["epsilon", "rho", "alpha", "relative_path"] if c in all_summary.columns]
    if sort_cols and not all_summary.empty:
        all_summary = all_summary.sort_values(sort_cols, na_position="last")

    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    all_summary.to_csv(summary_csv, index=False)
    print(f"Saved summary: {summary_csv}")

    if args.combined_csv is not None:
        if combined_frames:
            combined_df = pd.concat(combined_frames, ignore_index=True)
            args.combined_csv.parent.mkdir(parents=True, exist_ok=True)
            combined_df.to_csv(args.combined_csv, index=False)
            print(f"Saved combined rows: {args.combined_csv}")
        else:
            print("No combined rows to save.")

    print("\nSummary")
    print(f"Processed: {len(summary_records)}")
    print(f"Failed:    {len(failed_records)}")
    print(f"Total:     {len(prediction_files)}")


if __name__ == "__main__":
    main()
