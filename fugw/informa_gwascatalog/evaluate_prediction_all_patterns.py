#!/usr/bin/env python3

from pathlib import Path
import argparse

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import roc_curve, roc_auc_score, average_precision_score


def find_prediction_file(label_file: Path) -> Path | None:
    """
    Find the corresponding prediction file for a given *_addlabels.csv file.
    Supports both *_prediction.csv and *_predictions.csv.
    """

    base_stem = label_file.stem.replace("_addlabels", "")

    candidates = [
        label_file.with_name(base_stem + "_prediction.csv"),
        label_file.with_name(base_stem + "_predictions.csv"),
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    return None


def evaluate_one_pair(label_file: Path, prediction_file: Path, output_suffix: str = "_roc_curve.png") -> dict:
    """
    Evaluate predicted_label_top_pi and calibrated_pred_prob against complete_label.
    """

    result = {
        "label_file": str(label_file),
        "prediction_file": str(prediction_file),
        "status": "unknown",
        "n_total": None,
        "n_eval_predicted_label": None,
        "n_eval_score": None,
        "accuracy_top_pi": None,
        "roc_auc": None,
        "auprc": None,
        "roc_curve_file": None,
        "message": "",
    }

    try:
        # Read label-added file
        merged_df = pd.read_csv(label_file)

        required_label_cols = {"index", "source_label", "target_label"}
        missing_label_cols = required_label_cols - set(merged_df.columns)
        if missing_label_cols:
            result["status"] = "skipped"
            result["message"] = f"Missing columns in label file: {sorted(missing_label_cols)}"
            return result

        # Create complete_label from all rows
        merged_df["complete_label"] = (
            merged_df["source_label"] == merged_df["target_label"]
        ).astype(int)

        # Read prediction file
        res = pd.read_csv(prediction_file)

        required_pred_cols = {"index", "predicted_label_top_pi", "calibrated_pred_prob"}
        missing_pred_cols = required_pred_cols - set(res.columns)
        if missing_pred_cols:
            result["status"] = "skipped"
            result["message"] = f"Missing columns in prediction file: {sorted(missing_pred_cols)}"
            return result

        # Merge prediction results with complete labels
        merged_res = pd.merge(
            res[["index", "predicted_label_top_pi", "calibrated_pred_prob"]],
            merged_df[["index", "complete_label"]],
            on="index",
            how="right",
        )

        result["n_total"] = len(merged_res)

        # Calculate accuracy of predicted_label_top_pi
        df_acc = merged_res.dropna(subset=["predicted_label_top_pi", "complete_label"]).copy()

        if len(df_acc) == 0:
            result["status"] = "skipped"
            result["message"] = "No rows available for predicted_label_top_pi accuracy"
            return result

        df_acc["predicted_label_top_pi"] = df_acc["predicted_label_top_pi"].astype(int)
        df_acc["complete_label"] = df_acc["complete_label"].astype(int)

        correct = df_acc["predicted_label_top_pi"] == df_acc["complete_label"]
        accuracy_top_pi = float(correct.mean())

        result["n_eval_predicted_label"] = len(df_acc)
        result["accuracy_top_pi"] = accuracy_top_pi

        # Calculate ROC-AUC and AUPRC using calibrated_pred_prob
        df_score = merged_res.dropna(
            subset=["complete_label", "calibrated_pred_prob"]
        ).copy()

        if len(df_score) == 0:
            result["status"] = "partial"
            result["message"] = "Accuracy calculated, but no rows available for ROC/AUPRC"
            return result

        y_true = df_score["complete_label"].astype(int)
        y_score = df_score["calibrated_pred_prob"].astype(float)

        result["n_eval_score"] = len(df_score)

        # ROC-AUC requires both positive and negative classes
        if y_true.nunique() < 2:
            result["status"] = "partial"
            result["message"] = "Accuracy calculated, but ROC/AUPRC skipped because only one class exists"
            return result

        fpr, tpr, thresholds = roc_curve(y_true, y_score)
        auc = roc_auc_score(y_true, y_score)
        auprc = average_precision_score(y_true, y_score)

        result["roc_auc"] = float(auc)
        result["auprc"] = float(auprc)

        # Save ROC curve next to the prediction file
        roc_curve_file = prediction_file.with_name(prediction_file.stem + output_suffix)

        plt.figure(figsize=(5, 5))
        plt.plot(fpr, tpr, label=f"ROC-AUC = {auc:.3f}")
        plt.plot([0, 1], [0, 1], linestyle="--")
        plt.xlabel("False positive rate")
        plt.ylabel("True positive rate")
        plt.title(prediction_file.stem)
        plt.legend()
        plt.tight_layout()
        plt.savefig(roc_curve_file, dpi=300)
        plt.close()

        result["roc_curve_file"] = str(roc_curve_file)
        result["status"] = "completed"
        result["message"] = "Evaluation completed"

        return result

    except Exception as e:
        result["status"] = "failed"
        result["message"] = str(e)
        return result


def main() -> None:
    """
    Recursively evaluate all *_addlabels.csv files under the root directory.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate predicted_label_top_pi accuracy and ROC/AUPRC "
            "for all *_addlabels.csv and *_prediction(s).csv pairs."
        )
    )

    parser.add_argument(
        "--root-dir",
        type=Path,
        default=Path("output"),
        help="Root directory to search recursively.",
    )

    parser.add_argument(
        "--summary-file",
        type=Path,
        default=Path("evaluation_summary.csv"),
        help="Output summary CSV file.",
    )

    parser.add_argument(
        "--patterns",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4],
        help="Pattern IDs to evaluate.",
    )

    args = parser.parse_args()

    root_dir = args.root_dir

    if not root_dir.exists():
        raise FileNotFoundError(f"Root directory does not exist: {root_dir}")

    # Search target *_addlabels.csv files for pattern0 to pattern4
    label_files: list[Path] = []

    for pattern_id in args.patterns:
        target_name = f"feat1_pattern{pattern_id}_to_feat2_pattern{pattern_id}_addlabels.csv"
        label_files.extend(root_dir.rglob(target_name))

    label_files = sorted(set(label_files))

    if not label_files:
        print(f"No *_addlabels.csv files found under {root_dir}")
        return

    print(f"Found {len(label_files)} label files.")

    results = []

    for label_file in label_files:
        prediction_file = find_prediction_file(label_file)

        if prediction_file is None:
            result = {
                "label_file": str(label_file),
                "prediction_file": None,
                "status": "skipped",
                "n_total": None,
                "n_eval_predicted_label": None,
                "n_eval_score": None,
                "accuracy_top_pi": None,
                "roc_auc": None,
                "auprc": None,
                "roc_curve_file": None,
                "message": "Corresponding prediction file not found",
            }
            results.append(result)
            print(f"[SKIPPED] {label_file}")
            print("  Corresponding prediction file not found")
            continue

        result = evaluate_one_pair(
            label_file=label_file,
            prediction_file=prediction_file,
        )
        results.append(result)

        status = result["status"]
        print(f"[{status.upper()}] {label_file}")

        if result["accuracy_top_pi"] is not None:
            print(f"  Accuracy top-pi: {result['accuracy_top_pi']:.4f}")

        if result["roc_auc"] is not None:
            print(f"  ROC-AUC: {result['roc_auc']:.4f}")

        if result["auprc"] is not None:
            print(f"  AUPRC: {result['auprc']:.4f}")

        if result["message"]:
            print(f"  {result['message']}")

    summary_df = pd.DataFrame(results)
    summary_df.to_csv(args.summary_file, index=False)

    print("\nSummary saved:")
    print(args.summary_file)

    print("\nStatus counts:")
    print(summary_df["status"].value_counts())


if __name__ == "__main__":
    main()