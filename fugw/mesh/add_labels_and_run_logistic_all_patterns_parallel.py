#!/usr/bin/env python3

"""Prepare MeSH sampled labels and calibrated logistic predictions.

Reads output/openai/alpha*_rho*_eps*/feat_source_truepairsX_to_feat_target_truepairsX.csv.
Writes *_addlabels.csv and *_prediction.csv beside each input. Sampling uses
seed 42 by default. Logistic fitting reuses the meddic implementation; run
with a Python environment containing its numpy/pandas/scipy/scikit-learn dependencies.
"""

from pathlib import Path
import argparse
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_LOGISTIC_SCRIPT = BASE_DIR.parent / "meddic" / "prevalence_calibrated_logistic.py"


def process_one_csv(
    csv_path: Path,
    logistic_script: Path,
    sample_frac: float,
    random_state: int | None,
    covariate_cols: list[str],
    overwrite: bool,
) -> dict:
    """
    Process one CSV file:
    1. Sample rows.
    2. Add labels based on source_label and target_label agreement.
    3. Save *_addlabels.csv.
    4. Run prevalence_calibrated_logistic.py with the observed positive rate.
    """

    result = {
        "csv_path": str(csv_path),
        "status": "unknown",
        "message": "",
    }

    try:
        label_output_path = csv_path.with_name(csv_path.stem + "_addlabels.csv")
        prediction_output_path = csv_path.with_name(csv_path.stem + "_prediction.csv")

        if prediction_output_path.exists() and not overwrite:
            result["status"] = "skipped"
            result["message"] = f"Prediction output already exists: {prediction_output_path}"
            return result

        df = pd.read_csv(csv_path)

        # Check required columns for label generation
        required_cols = {"source_label", "target_label"}
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            result["status"] = "skipped"
            result["message"] = f"Missing columns: {sorted(missing_cols)}"
            return result

        # Check required covariate columns for logistic regression
        missing_covariates = set(covariate_cols) - set(df.columns)
        if missing_covariates:
            result["status"] = "skipped"
            result["message"] = f"Missing covariate columns: {sorted(missing_covariates)}"
            return result

        # Sample a fraction of rows
        sub = df.sample(frac=sample_frac, random_state=random_state).copy()

        if len(sub) == 0:
            result["status"] = "skipped"
            result["message"] = "Sampled subset is empty"
            return result

        # Assign label = 1 when source_label and target_label match, otherwise 0
        flg = sub["source_label"] == sub["target_label"]
        sub["label"] = flg.astype(int)

        # Calculate the observed positive rate in the labeled subset
        positive_rate = float(sub["label"].mean())

        n_positive = int(sub["label"].sum())
        n_negative = int((sub["label"] == 0).sum())

        # Logistic regression requires both positive and negative labels
        if n_positive == 0 or n_negative == 0:
            result["status"] = "skipped"
            result["message"] = (
                f"Only one class in sampled labels: "
                f"positive={n_positive}, negative={n_negative}"
            )
            return result

        # Merge sampled labels back to the original dataframe by index
        merged_df = pd.merge(
            df,
            sub["label"],
            how="outer",
            left_index=True,
            right_index=True,
        )

        # Reset index to preserve the original row index as a column
        merged_df = merged_df.reset_index()

        # Save label-added CSV file
        merged_df.to_csv(label_output_path, index=False)

        # Run prevalence_calibrated_logistic.py
        cmd = [
            sys.executable,
            str(logistic_script),
            "--input",
            str(label_output_path),
            "--output",
            str(prediction_output_path),
            "--label-col",
            "label",
            "--id-col",
            "index",
            "--positive-rate",
            str(positive_rate),
            "--covariate-cols",
            ",".join(covariate_cols),
            "--top-pi-label",
        ]

        completed = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
        )

        result["status"] = "completed"
        result["message"] = (
            f"positive={n_positive}, negative={n_negative}, "
            f"positive_rate={positive_rate:.6f}, "
            f"label_output={label_output_path}, "
            f"prediction_output={prediction_output_path}"
        )

        if completed.stdout:
            result["stdout"] = completed.stdout

        if completed.stderr:
            result["stderr"] = completed.stderr

        return result

    except subprocess.CalledProcessError as e:
        result["status"] = "failed"
        result["message"] = (
            f"prevalence_calibrated_logistic.py failed with return code {e.returncode}"
        )
        result["stdout"] = e.stdout
        result["stderr"] = e.stderr
        return result

    except Exception as e:
        result["status"] = "failed"
        result["message"] = str(e)
        return result


def find_target_csvs(root_dir: Path, truepair_ratios: list[str]) -> list[Path]:
    """
    Recursively find MeSH matching CSVs for the requested true-pair ratios.
    """

    csv_paths: list[Path] = []

    for ratio in truepair_ratios:
        target_file = f"feat_source_truepairs{ratio}_to_feat_target_truepairs{ratio}.csv"
        csv_paths.extend(root_dir.rglob(target_file))

    return sorted(set(csv_paths))


def main() -> None:
    """
    Search matching CSV files under output/openai and process them in parallel.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Add sampled labels to MeSH truepairs CSV files and run "
            "prevalence_calibrated_logistic.py in parallel."
        )
    )

    parser.add_argument(
        "--root-dir",
        type=Path,
        default=BASE_DIR / "output" / "openai",
        help="Root directory to search recursively.",
    )

    parser.add_argument(
        "--logistic-script",
        type=Path,
        default=DEFAULT_LOGISTIC_SCRIPT,
        help="Path to prevalence_calibrated_logistic.py.",
    )

    parser.add_argument(
        "--truepair-ratios",
        choices=["1_0", "0_8", "0_6", "0_4", "0_2"],
        nargs="+",
        default=["1_0", "0_8", "0_6", "0_4", "0_2"],
        help="True-pair ratios to process (e.g. 1_0 0_8).",
    )

    parser.add_argument(
        "--sample-frac",
        type=float,
        default=0.1,
        help="Fraction of rows to sample for label generation.",
    )

    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for row sampling (default: 42).",
    )

    parser.add_argument(
        "--covariate-cols",
        type=str,
        default="pi_score,m_source,c_source",
        help="Comma-separated covariate columns for logistic regression.",
    )

    parser.add_argument(
        "--n-jobs",
        type=int,
        default=4,
        help="Number of parallel worker processes.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing *_prediction.csv files.",
    )

    args = parser.parse_args()

    if not 0 < args.sample_frac < 1:
        parser.error("--sample-frac must be strictly between 0 and 1.")
    if args.n_jobs < 1:
        parser.error("--n-jobs must be at least 1.")

    root_dir = args.root_dir.resolve()
    logistic_script = args.logistic_script.resolve()
    covariate_cols = [c.strip() for c in args.covariate_cols.split(",") if c.strip()]

    if not root_dir.exists():
        raise FileNotFoundError(f"Root directory does not exist: {root_dir}")

    if not logistic_script.exists():
        raise FileNotFoundError(f"Logistic script does not exist: {logistic_script}")

    csv_paths = find_target_csvs(root_dir=root_dir, truepair_ratios=args.truepair_ratios)

    if not csv_paths:
        print(f"No target CSV files found under {root_dir}")
        return

    print(f"Found {len(csv_paths)} target CSV files.")
    print(f"Using {args.n_jobs} parallel workers; sampling seed={args.random_state}.")

    completed_count = 0
    skipped_count = 0
    failed_count = 0

    with ProcessPoolExecutor(max_workers=args.n_jobs) as executor:
        futures = [
            executor.submit(
                process_one_csv,
                csv_path,
                logistic_script,
                args.sample_frac,
                args.random_state,
                covariate_cols,
                args.overwrite,
            )
            for csv_path in csv_paths
        ]

        for future in as_completed(futures):
            result = future.result()

            status = result["status"]
            csv_path = result["csv_path"]
            message = result["message"]

            if status == "completed":
                completed_count += 1
                print(f"[COMPLETED] {csv_path}")
                print(f"  {message}")

            elif status == "skipped":
                skipped_count += 1
                print(f"[SKIPPED] {csv_path}")
                print(f"  {message}")

            else:
                failed_count += 1
                print(f"[FAILED] {csv_path}")
                print(f"  {message}")

                if result.get("stdout"):
                    print("  STDOUT:")
                    print(result["stdout"])

                if result.get("stderr"):
                    print("  STDERR:")
                    print(result["stderr"])

    print("\nSummary")
    print(f"Completed: {completed_count}")
    print(f"Skipped:   {skipped_count}")
    print(f"Failed:    {failed_count}")


if __name__ == "__main__":
    main()
