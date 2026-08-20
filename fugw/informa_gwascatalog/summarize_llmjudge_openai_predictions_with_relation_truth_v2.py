#!/usr/bin/env python3
"""
Summarize *_llmjudge_openai_prediction.csv files using relation-derived truth labels.

This version handles the common case where prevalence_calibrated_logistic.py
outputs predictions only for unlabeled rows, not for all rows.

For each prediction file:

    <base>_llmjudge_openai_prediction.csv

the script looks for:

    <base>_llmjudge_openai_addlabels.csv
    <base>_llmjudge_openai.csv

Alignment strategy
------------------
1. If prediction rows have an explicit index/source_idx shared with addlabels,
   align by that column.
2. Else, if prediction row count equals the number of unlabeled rows in
   addlabels, align prediction rows to the unlabeled rows of addlabels by order.
   This is the expected behavior when prevalence_calibrated_logistic.py predicts
   only the rows whose label is NA.
3. Else, if prediction row count equals judge row count, align to judge by order.
4. Otherwise, report an informative error.

Truth labels are always derived from relation:
    #yes / possibly / possible -> 1
    yes / related -> 1
    no                        -> 0
    other / missing           -> NA

Example
-------
python3 summarize_llmjudge_openai_predictions_with_relation_truth_v2.py \
  --root-dir output \
  --summary-csv output/llmjudge_openai_prediction_summary_with_relation_truth_v2.csv \
  --combined-csv output/llmjudge_openai_prediction_combined_with_relation_truth_v2.csv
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


def normalize_relation(value: Any) -> str:
    if pd.isna(value):
        return "missing"
    s = str(value).strip().lower()
    if s == "possible":
        #return "possibly"
        return "related"
    if s == "possibly":
        return "related"
    #if s in {"yes", "possibly", "no"}:
    if s in {"yes", "related", "no"}:
        return s
    if s in {"", "nan", "none", "null"}:
        return "missing"
    return "other"


def relation_to_truth_label(value: Any):
    s = normalize_relation(value)
    #if s in {"yes", "possibly"}:
    if s in {"yes", "related"}:
        return 1
    if s == "no":
        return 0
    return pd.NA


def prediction_to_base_stem(prediction_path: Path) -> str:
    name = prediction_path.name
    for suffix in PREDICTION_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    raise ValueError(f"Unsupported prediction filename: {prediction_path}")


def prediction_to_judge_path(prediction_path: Path) -> Path:
    base = prediction_to_base_stem(prediction_path)
    return prediction_path.with_name(base + "_llmjudge_openai.csv")


def prediction_to_addlabels_path(prediction_path: Path) -> Path:
    base = prediction_to_base_stem(prediction_path)
    return prediction_path.with_name(base + "_llmjudge_openai_addlabels.csv")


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
    return path.is_file() and any(path.name.endswith(s) for s in PREDICTION_SUFFIXES)


def find_prediction_files(root_dir: Path, name_glob: str) -> list[Path]:
    return sorted(set(p for p in root_dir.rglob(name_glob) if is_prediction_file(p)))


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


def add_truth_columns(df: pd.DataFrame, relation_col: str = "relation") -> pd.DataFrame:
    out = df.copy()
    if relation_col not in out.columns:
        raise ValueError(f"Missing relation column: {relation_col}")
    out["truth_relation"] = out[relation_col]
    out["truth_relation_normalized"] = out["truth_relation"].map(normalize_relation)
    out["truth_label"] = out["truth_relation"].map(relation_to_truth_label).astype("Int64")
    return out


def align_predictions_with_truth(
    pred_df: pd.DataFrame,
    addlabels_df: pd.DataFrame | None,
    judge_df: pd.DataFrame,
) -> tuple[pd.DataFrame, str]:
    """
    Return prediction rows plus truth_relation/truth_label.
    """
    pred = pred_df.copy()
    judge_truth = add_truth_columns(judge_df)

    # Best case: predictions already include relation.
    if "relation" in pred.columns:
        pred_truth = add_truth_columns(pred)
        return pred_truth, "prediction_relation"

    # Try explicit alignment with addlabels first.
    if addlabels_df is not None:
        add = addlabels_df.copy()

        # If addlabels has relation, use it directly. Otherwise merge relation from judge.
        if "relation" in add.columns:
            add_truth = add_truth_columns(add)
        else:
            if "index" in add.columns and "index" in judge_truth.columns:
                truth_small = judge_truth[["index", "truth_relation", "truth_relation_normalized", "truth_label"]]
                add_truth = add.merge(truth_small, on="index", how="left", validate="m:1")
            elif "source_idx" in add.columns and "source_idx" in judge_truth.columns:
                truth_small = judge_truth[["source_idx", "truth_relation", "truth_relation_normalized", "truth_label"]]
                add_truth = add.merge(truth_small, on="source_idx", how="left", validate="m:1")
            elif len(add) == len(judge_truth):
                add_truth = add.copy()
                add_truth["truth_relation"] = judge_truth["truth_relation"].to_numpy()
                add_truth["truth_relation_normalized"] = judge_truth["truth_relation_normalized"].to_numpy()
                add_truth["truth_label"] = judge_truth["truth_label"].to_numpy()
            else:
                add_truth = add.copy()

        # 1. Explicit id alignment.
        for key in ["index", "source_idx", "row_index"]:
            if key in pred.columns and key in add_truth.columns:
                truth_cols = [key, "truth_relation", "truth_relation_normalized", "truth_label"]
                if all(c in add_truth.columns for c in truth_cols):
                    truth_small = add_truth[truth_cols].drop_duplicates(subset=[key], keep="first")
                    out = pred.merge(truth_small, on=key, how="left", validate="m:1")
                    return out, key

        # 2. Expected case: prediction rows are exactly the unlabeled rows.
        if "label" in add_truth.columns and all(c in add_truth.columns for c in ["truth_relation", "truth_label"]):
            labels = pd.to_numeric(add_truth["label"], errors="coerce")
            unlabeled = add_truth[labels.isna()].copy().reset_index(drop=True)
            if len(pred) == len(unlabeled):
                out = pred.reset_index(drop=True).copy()
                out["truth_relation"] = unlabeled["truth_relation"].to_numpy()
                out["truth_relation_normalized"] = unlabeled["truth_relation_normalized"].to_numpy()
                out["truth_label"] = unlabeled["truth_label"].to_numpy()

                # Preserve useful identifiers from addlabels when absent from pred.
                for col in ["index", "source_idx", "target_idx", "source_label", "target_label"]:
                    if col in unlabeled.columns and col not in out.columns:
                        out[col] = unlabeled[col].to_numpy()

                return out, "addlabels_unlabeled_row_order"

    # 3. Explicit alignment directly with judge.
    for key in ["index", "source_idx", "row_index"]:
        if key in pred.columns and key in judge_truth.columns:
            truth_cols = [key, "truth_relation", "truth_relation_normalized", "truth_label"]
            truth_small = judge_truth[truth_cols].drop_duplicates(subset=[key], keep="first")
            out = pred.merge(truth_small, on=key, how="left", validate="m:1")
            return out, key + "_judge"

    # 4. Full row-order fallback.
    if len(pred) == len(judge_truth):
        out = pred.copy()
        out["truth_relation"] = judge_truth["truth_relation"].to_numpy()
        out["truth_relation_normalized"] = judge_truth["truth_relation_normalized"].to_numpy()
        out["truth_label"] = judge_truth["truth_label"].to_numpy()
        return out, "judge_row_order"

    raise ValueError(
        "Cannot align prediction rows with truth. "
        f"prediction rows={len(pred)}, judge rows={len(judge_truth)}, "
        f"addlabels rows={len(addlabels_df) if addlabels_df is not None else 'missing'}."
    )


def summarize_one_file(path: Path, root_dir: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    pred_df = pd.read_csv(path)

    judge_path = prediction_to_judge_path(path)
    addlabels_path = prediction_to_addlabels_path(path)

    if not judge_path.exists():
        raise FileNotFoundError(f"Corresponding judge CSV not found: {judge_path}")

    judge_df = pd.read_csv(judge_path)
    addlabels_df = pd.read_csv(addlabels_path) if addlabels_path.exists() else None

    aligned, alignment = align_predictions_with_truth(
        pred_df=pred_df,
        addlabels_df=addlabels_df,
        judge_df=judge_df,
    )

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

    truth_label = pd.to_numeric(aligned["truth_label"], errors="coerce")
    prob = to_numeric_series(aligned, prob_col)
    pred = to_numeric_series(aligned, pred_col)

    truth_counts = aligned["truth_relation_normalized"].value_counts(dropna=False)

    summary: dict[str, Any] = {
        "prediction_csv": str(path),
        "judge_csv": str(judge_path),
        "addlabels_csv": str(addlabels_path) if addlabels_path.exists() else "",
        "relative_path": rel_path,
        "filename": path.name,
        "parent_dir": str(path.parent),
        **params,
        "n_rows": int(len(aligned)),
        "alignment": alignment,
        "prob_col": prob_col or "",
        "pred_col": pred_col or "",
        "n_truth_labeled": int(truth_label.notna().sum()),
        "n_truth_unlabeled": int(truth_label.isna().sum()),
        "n_truth_positive": int((truth_label == 1).sum()),
        "n_truth_negative": int((truth_label == 0).sum()),
        "truth_positive_rate": safe_mean(truth_label),
        "truth_relation_yes": int(truth_counts.get("yes", 0)),
        #"truth_relation_possibly": int(truth_counts.get("possibly", 0)),
        "truth_relation_related": int(truth_counts.get("related", 0)),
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

    combined = aligned.copy()
    combined.insert(0, "prediction_csv", str(path))
    combined.insert(1, "judge_csv", str(judge_path))
    combined.insert(2, "addlabels_csv", str(addlabels_path) if addlabels_path.exists() else "")
    combined.insert(3, "relative_path", rel_path)
    combined.insert(4, "alignment", alignment)
    combined.insert(5, "alpha", summary["alpha"])
    combined.insert(6, "rho", summary["rho"])
    combined.insert(7, "epsilon", summary["epsilon"])

    return summary, combined


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize *_llmjudge_openai_prediction.csv using truth labels "
            "created from the corresponding *_llmjudge_openai.csv relation column. "
            "This v2 version supports prediction files that contain only unlabeled rows."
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
            "Default: <root-dir>/llmjudge_openai_prediction_summary_with_relation_truth_v2.csv"
        ),
    )
    parser.add_argument(
        "--combined-csv",
        type=Path,
        default=None,
        help="Optional row-level combined CSV path.",
    )

    args = parser.parse_args()

    root_dir = args.root_dir
    if not root_dir.exists():
        raise FileNotFoundError(f"Root directory does not exist: {root_dir}")

    summary_csv = args.summary_csv
    if summary_csv is None:
        summary_csv = root_dir / "llmjudge_openai_prediction_summary_with_relation_truth_v2.csv"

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
