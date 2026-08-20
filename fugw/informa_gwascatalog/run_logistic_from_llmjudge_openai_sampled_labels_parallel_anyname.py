#!/usr/bin/env python3

from pathlib import Path
import argparse
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd


POSITIVE_RELATIONS = {"yes", "possibly", "possible", "related"}
NEGATIVE_RELATIONS = {"no"}


def normalize_relation(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().lower()


def relation_to_label(value):
    """
    yes / possibly / possible / related -> 1
    no                         -> 0
    others                     -> NA
    """
    relation = normalize_relation(value)

    if relation in POSITIVE_RELATIONS:
        return 1

    if relation in NEGATIVE_RELATIONS:
        return 0

    return pd.NA


def process_one_llmjudge_csv(
    csv_path: Path,
    logistic_script: Path,
    sample_frac: float,
    random_state: int | None,
    covariate_cols: list[str],
    overwrite: bool,
) -> dict:
    """
    Process one *_llmjudge_openai.csv file:
    1. Read the *_llmjudge_openai.csv file itself.
    2. Sample rows.
    3. Create labels from relation in the sampled subset:
         yes / possibly / possible / related -> 1
         no                                  -> 0
    4. Merge sampled labels back to all rows, leaving non-sampled rows unlabeled.
    5. Save *_addlabels.csv.
    6. Run prevalence_calibrated_logistic.py with the observed positive rate
       in the sampled labeled subset.
    """

    result = {
        "csv_path": str(csv_path),
        "status": "unknown",
        "message": "",
    }

    try:
        if not csv_path.name.endswith("_llmjudge_openai.csv"):
            result["status"] = "skipped"
            result["message"] = "Input is not *_llmjudge_openai.csv"
            return result

        label_output_path = csv_path.with_name(csv_path.stem + "_addlabels.csv")
        prediction_output_path = csv_path.with_name(csv_path.stem + "_prediction.csv")

        if prediction_output_path.exists() and not overwrite:
            result["status"] = "skipped"
            result["message"] = f"Prediction output already exists: {prediction_output_path}"
            return result

        df = pd.read_csv(csv_path)

        if "relation" not in df.columns:
            result["status"] = "skipped"
            result["message"] = "Missing relation column"
            return result

        # Check required covariate columns for logistic regression.
        missing_covariates = set(covariate_cols) - set(df.columns)
        if missing_covariates:
            result["status"] = "skipped"
            result["message"] = f"Missing covariate columns: {sorted(missing_covariates)}"
            return result

        if len(df) == 0:
            result["status"] = "skipped"
            result["message"] = "Input CSV is empty"
            return result

        # Preserve original row index for prevalence_calibrated_logistic.py.
        df_with_index = df.reset_index()

        # Sample a fraction of rows from the LLM judge CSV.
        sub = df_with_index.sample(frac=sample_frac, random_state=random_state).copy()

        if len(sub) == 0:
            result["status"] = "skipped"
            result["message"] = "Sampled subset is empty"
            return result

        # Assign labels only to sampled rows.
        sub["label"] = sub["relation"].map(relation_to_label).astype("Int64")

        # Rows with unrecognized/missing relation cannot be used as labeled examples.
        labeled_sub = sub.dropna(subset=["label"]).copy()

        if len(labeled_sub) == 0:
            result["status"] = "skipped"
            result["message"] = "No valid yes/possibly/possible/no labels in sampled subset"
            return result

        positive_rate = float(labeled_sub["label"].mean())

        n_positive = int((labeled_sub["label"] == 1).sum())
        n_negative = int((labeled_sub["label"] == 0).sum())
        n_invalid_sampled = int(sub["label"].isna().sum())
        n_unlabeled_total = int(len(df_with_index) - len(labeled_sub))

        # Logistic regression requires both positive and negative labels.
        if n_positive == 0 or n_negative == 0:
            result["status"] = "skipped"
            result["message"] = (
                f"Only one class in sampled labels: "
                f"positive={n_positive}, negative={n_negative}, "
                f"invalid_sampled={n_invalid_sampled}"
            )
            return result

        # Merge sampled labels back to the original dataframe by preserved row index.
        label_df = labeled_sub[["index", "label"]].copy()

        merged_df = pd.merge(
            df_with_index,
            label_df,
            how="left",
            on="index",
            validate="1:1",
        )

        merged_df["relation_normalized"] = merged_df["relation"].map(normalize_relation)

        # Save label-added CSV file.
        # Non-sampled rows have NA label and are treated as unlabeled by
        # prevalence_calibrated_logistic.py.
        merged_df.to_csv(label_output_path, index=False)

        # Run prevalence_calibrated_logistic.py.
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
            f"sample_frac={sample_frac}, "
            f"sampled={len(sub)}, labeled_sampled={len(labeled_sub)}, "
            f"positive={n_positive}, negative={n_negative}, "
            f"invalid_sampled={n_invalid_sampled}, "
            f"unlabeled_total={n_unlabeled_total}, "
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


def is_target_llmjudge_csv(path: Path) -> bool:
    """
    Return True for original LLM-judge result CSVs.

    This intentionally does not assume names such as
    feat1_pattern0_to_feat2_pattern0_llmjudge_openai.csv.

    Included:
        *_llmjudge_openai.csv

    Excluded:
        *_llmjudge_openai_addlabels.csv
        *_llmjudge_openai_prediction.csv
        *_llmjudge_openai_predictions.csv
        evaluation_summary.csv
    """
    name = path.name

    if not name.endswith("_llmjudge_openai.csv"):
        return False

    excluded_suffixes = (
        "_llmjudge_openai_addlabels.csv",
        "_llmjudge_openai_prediction.csv",
        "_llmjudge_openai_predictions.csv",
    )

    if any(name.endswith(s) for s in excluded_suffixes):
        return False

    if name == "evaluation_summary.csv":
        return False

    return True


def find_target_csvs(root_dir: Path, name_glob: str = "*_llmjudge_openai.csv") -> list[Path]:
    """
    Recursively find LLM-judge CSV files under root_dir.

    By default, this processes every file matching:

        *_llmjudge_openai.csv

    It does not require pattern identifiers in the filename.
    """

    csv_paths = [
        p
        for p in root_dir.rglob(name_glob)
        if p.is_file() and is_target_llmjudge_csv(p)
    ]

    return sorted(set(csv_paths))


def main() -> None:
    """
    Search all matching *_llmjudge_openai.csv files under output/ and process them in parallel.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Sample rows from *_llmjudge_openai.csv, create labels from relation, "
            "and run prevalence_calibrated_logistic.py in parallel."
        )
    )

    parser.add_argument(
        "--root-dir",
        type=Path,
        default=Path("output"),
        help="Root directory to search recursively.",
    )

    parser.add_argument(
        "--logistic-script",
        type=Path,
        default=Path("prevalence_calibrated_logistic.py"),
        help="Path to prevalence_calibrated_logistic.py.",
    )

    parser.add_argument(
        "--name-glob",
        type=str,
        default="*_llmjudge_openai.csv",
        help=(
            "Glob pattern used under --root-dir to find LLM judge CSVs. "
            "Default: *_llmjudge_openai.csv. "
            "The script no longer requires pattern identifiers in filenames."
        ),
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
        default=None,
        help="Random seed for sampling. Use None for non-deterministic sampling.",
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

    root_dir = args.root_dir
    logistic_script = args.logistic_script
    covariate_cols = [c.strip() for c in args.covariate_cols.split(",") if c.strip()]

    if not root_dir.exists():
        raise FileNotFoundError(f"Root directory does not exist: {root_dir}")

    if not logistic_script.exists():
        raise FileNotFoundError(f"Logistic script does not exist: {logistic_script}")

    if not (0 < args.sample_frac <= 1):
        raise ValueError("--sample-frac must be in the interval (0, 1].")

    csv_paths = find_target_csvs(root_dir=root_dir, name_glob=args.name_glob)

    if not csv_paths:
        print(f"No *_llmjudge_openai.csv target files found under {root_dir}")
        return

    print(f"Found {len(csv_paths)} target LLM judge CSV files.")
    print(f"Using {args.n_jobs} parallel workers.")

    completed_count = 0
    skipped_count = 0
    failed_count = 0

    with ProcessPoolExecutor(max_workers=args.n_jobs) as executor:
        futures = [
            executor.submit(
                process_one_llmjudge_csv,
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
