#!/usr/bin/env python3
"""
Create binary labels from *_llmjudge_openai.csv and run prevalence_calibrated_logistic.py.

Label rule
----------
relation == "yes" or "possibly" or "possible" or "related" -> complete_label = 1
relation == "no"                              -> complete_label = 0
other / missing relation values               -> complete_label = NA by default

This script follows the workflow style of add_labels_and_run_logistic_all_patterns_parallel.py:
- recursively scans output/alpha*_rho*_eps*/ directories,
- processes all pattern CSV files in parallel,
- writes *_addlabels.csv,
- runs prevalence_calibrated_logistic.py,
- writes *_predictions.csv,
- writes evaluation_summary.csv.

Expected input per original CSV:
    <name>.csv
    <name>_llmjudge_openai.csv

Example:
    output/alpha0.90_rho50_eps1e-05/feat1_pattern0_to_feat2_pattern0.csv
    output/alpha0.90_rho50_eps1e-05/feat1_pattern0_to_feat2_pattern0_llmjudge_openai.csv

Output:
    output/alpha0.90_rho50_eps1e-05/feat1_pattern0_to_feat2_pattern0_addlabels.csv
    output/alpha0.90_rho50_eps1e-05/feat1_pattern0_to_feat2_pattern0_predictions.csv
    output/evaluation_summary.csv
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_OUTPUT_DIR = "output"
DEFAULT_LOGISTIC_SCRIPT = "prevalence_calibrated_logistic.py"

EXCLUDE_SUFFIXES = (
    "_predictions.csv",
    "_addlabels.csv",
    "_llmjudge_openai.csv",
    "_llmjudge_claude.csv",
)


def normalize_relation(value: Any) -> str:
    if pd.isna(value):
        return "missing"
    s = str(value).strip().lower()
    #if s in {"yes", "possibly", "possible"}:
    if s in {"yes", "possibly", "possible", "related"}:
        return "positive"
    if s == "no":
        return "negative"
    return "missing"


def relation_to_label(value: Any, missing_label: str = "nan"):
    rel = normalize_relation(value)
    if rel == "positive":
        return 1
    if rel == "negative":
        return 0
    if missing_label == "nan":
        return np.nan
    if missing_label == "zero":
        return 0
    if missing_label == "one":
        return 1
    raise ValueError(f"Unsupported missing_label: {missing_label}")


def parse_params_from_dirname(dirname: str) -> dict[str, float]:
    pattern = (
        r"alpha(?P<alpha>[-+0-9.eE]+)"
        r"_rho(?P<rho>[-+0-9.eE]+)"
        r"_eps(?P<epsilon>[-+0-9.eE]+)"
    )
    match = re.fullmatch(pattern, dirname)
    if match is None:
        raise ValueError(
            f"Cannot parse parameters from directory name: {dirname}. "
            "Expected format: alpha0.50_rho0.1_eps1e-04"
        )
    return {
        "alpha": float(match.group("alpha")),
        "rho": float(match.group("rho")),
        "epsilon": float(match.group("epsilon")),
    }


def is_candidate_csv(path: Path) -> bool:
    if path.name == "evaluation_summary.csv":
        return False
    return path.suffix == ".csv" and not any(path.name.endswith(s) for s in EXCLUDE_SUFFIXES)


def discover_original_csv_files(root: Path) -> list[Path]:
    candidates = []
    for p in root.rglob("*.csv"):
        if not is_candidate_csv(p):
            continue
        try:
            parse_params_from_dirname(p.parent.name)
        except ValueError:
            continue
        llmjudge = p.with_name(f"{p.stem}_llmjudge_openai.csv")
        if llmjudge.exists():
            candidates.append(p)
        else:
            print(f"[Warning] Skip {p}: missing {llmjudge}", file=sys.stderr)
    return sorted(candidates)


def choose_merge_keys(original: pd.DataFrame, judge: pd.DataFrame) -> list[str] | None:
    # source_idx is preferred because relation columns were created by matching source_idx.
    for cols in (
        ["source_idx"],
        ["source_idx", "target_idx"],
        ["source_label", "target_label"],
    ):
        if all(c in original.columns for c in cols) and all(c in judge.columns for c in cols):
            return cols
    return None


def add_labels_from_llmjudge(
    original_csv: Path,
    label_col: str,
    relation_col: str,
    missing_relation_label: str,
    output_csv: Path | None = None,
) -> dict[str, Any]:
    judge_csv = original_csv.with_name(f"{original_csv.stem}_llmjudge_openai.csv")
    if output_csv is None:
        output_csv = original_csv.with_name(f"{original_csv.stem}_addlabels.csv")

    original = pd.read_csv(original_csv)
    judge = pd.read_csv(judge_csv)

    if relation_col not in judge.columns:
        raise ValueError(f"{judge_csv} does not contain relation column: {relation_col}")

    original = original.copy()
    judge = judge.copy()

    # Keep a stable local row id used by many logistic scripts.
    if "index" not in original.columns:
        original.insert(0, "index", np.arange(len(original), dtype=int))

    merge_keys = choose_merge_keys(original, judge)

    if merge_keys is not None:
        judge_small = judge[merge_keys + [relation_col]].copy()
        if judge_small.duplicated(subset=merge_keys).any():
            n_dup = int(judge_small.duplicated(subset=merge_keys).sum())
            print(
                f"[Warning] {judge_csv}: {n_dup} duplicated rows for keys {merge_keys}; "
                "keeping the first occurrence.",
                file=sys.stderr,
            )
            judge_small = judge_small.drop_duplicates(subset=merge_keys, keep="first")

        merged = original.merge(
            judge_small.rename(columns={relation_col: "llmjudge_relation"}),
            on=merge_keys,
            how="left",
            validate="m:1",
        )
    else:
        if len(original) != len(judge):
            print(
                f"[Warning] Row count mismatch, using positional alignment with padding/truncation: "
                f"{original_csv} has {len(original)}, {judge_csv} has {len(judge)}",
                file=sys.stderr,
            )
        relation_values = judge[relation_col].tolist()
        if len(relation_values) < len(original):
            relation_values = relation_values + [np.nan] * (len(original) - len(relation_values))
        else:
            relation_values = relation_values[: len(original)]
        merged = original.copy()
        merged["llmjudge_relation"] = relation_values

    merged["llmjudge_relation_normalized"] = merged["llmjudge_relation"].map(normalize_relation)
    merged[label_col] = merged["llmjudge_relation"].map(
        lambda x: relation_to_label(x, missing_label=missing_relation_label)
    )

    if missing_relation_label == "nan":
        merged[label_col] = pd.Series(merged[label_col], dtype="Int64")
    else:
        merged[label_col] = merged[label_col].astype(int)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_csv, index=False)

    counts = merged[label_col].value_counts(dropna=False).to_dict()
    rel_counts = merged["llmjudge_relation_normalized"].value_counts(dropna=False).to_dict()

    return {
        "original_csv": str(original_csv),
        "judge_csv": str(judge_csv),
        "addlabels_csv": str(output_csv),
        "n_rows": int(len(merged)),
        "n_positive": int((merged[label_col] == 1).sum(skipna=True)),
        "n_negative": int((merged[label_col] == 0).sum(skipna=True)),
        "n_unlabeled": int(merged[label_col].isna().sum()),
        "label_counts": json.dumps({str(k): int(v) for k, v in counts.items()}, ensure_ascii=False),
        "relation_counts": json.dumps({str(k): int(v) for k, v in rel_counts.items()}, ensure_ascii=False),
    }


def build_logistic_command(
    python_exe: str,
    logistic_script: Path,
    input_csv: Path,
    output_csv: Path,
    label_col: str,
    id_col: str,
    positive_rate: float | None,
    top_pi_label: bool,
    extra_args: list[str],
) -> list[str]:
    cmd = [
        python_exe,
        str(logistic_script),
        "--input",
        str(input_csv),
        "--output",
        str(output_csv),
        "--label-col",
        label_col,
        "--id-col",
        id_col,
    ]

    if positive_rate is not None:
        cmd.extend(["--positive-rate", str(positive_rate)])

    if top_pi_label:
        cmd.append("--top-pi-label")

    cmd.extend(extra_args)
    return cmd


def run_one(original_csv: Path, args: argparse.Namespace) -> dict[str, Any]:
    param = parse_params_from_dirname(original_csv.parent.name)
    addlabels_csv = original_csv.with_name(f"{original_csv.stem}_addlabels.csv")
    predictions_csv = original_csv.with_name(f"{original_csv.stem}_predictions.csv")

    record = {
        "csv_file": str(original_csv),
        "addlabels_csv": str(addlabels_csv),
        "predictions_csv": str(predictions_csv),
        **param,
        "status": "started",
        "returncode": np.nan,
        "stdout_tail": "",
        "stderr_tail": "",
        "error": "",
    }

    try:
        label_info = add_labels_from_llmjudge(
            original_csv=original_csv,
            label_col=args.label_col,
            relation_col=args.relation_col,
            missing_relation_label=args.missing_relation_label,
            output_csv=addlabels_csv,
        )
        record.update(label_info)

        if args.make_labels_only:
            record["status"] = "labels_only"
            return record

        n_pos = int(label_info["n_positive"])
        n_neg = int(label_info["n_negative"])
        n_unlab = int(label_info["n_unlabeled"])

        if n_pos == 0 or n_neg == 0:
            record["status"] = "skipped_no_two_classes"
            record["error"] = f"Need both positive and negative labels; n_positive={n_pos}, n_negative={n_neg}"
            return record

        if n_unlab == 0:
            record["status"] = "skipped_no_unlabeled"
            record["error"] = (
                "No unlabeled rows. prevalence_calibrated_logistic.py expects some NA labels "
                "for prediction/calibration. Use --missing-relation-label nan and keep some missing/unknown rows, "
                "or adapt the logistic script for fully labeled evaluation."
            )
            return record

        cmd = build_logistic_command(
            python_exe=args.python_exe,
            logistic_script=Path(args.logistic_script),
            input_csv=addlabels_csv,
            output_csv=predictions_csv,
            label_col=args.label_col,
            id_col=args.id_col,
            positive_rate=args.positive_rate,
            top_pi_label=args.top_pi_label,
            extra_args=args.extra_args,
        )
        record["command"] = shlex.join(cmd)

        if args.dry_run:
            record["status"] = "dry_run"
            return record

        completed = subprocess.run(cmd, text=True, capture_output=True, check=False)
        record["returncode"] = int(completed.returncode)
        record["stdout_tail"] = completed.stdout[-2000:]
        record["stderr_tail"] = completed.stderr[-2000:]

        if completed.returncode == 0:
            record["status"] = "completed"
        else:
            record["status"] = "failed"
            record["error"] = f"prevalence_calibrated_logistic.py failed with returncode={completed.returncode}"

        return record

    except Exception as exc:
        record["status"] = "failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        return record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create complete_label from *_llmjudge_openai.csv relation values and run "
            "prevalence_calibrated_logistic.py for all pattern CSV files in parallel."
        )
    )
    parser.add_argument("--root", default=DEFAULT_OUTPUT_DIR, help="Root output directory. Default: output")
    parser.add_argument(
        "--logistic-script",
        default=DEFAULT_LOGISTIC_SCRIPT,
        help="Path to prevalence_calibrated_logistic.py. Default: prevalence_calibrated_logistic.py",
    )
    parser.add_argument("--python-exe", default=sys.executable, help="Python executable for subprocess calls.")
    parser.add_argument("--jobs", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)))
    parser.add_argument("--label-col", default="complete_label")
    parser.add_argument("--id-col", default="index")
    parser.add_argument("--relation-col", default="relation")
    parser.add_argument(
        "--missing-relation-label",
        default="nan",
        choices=["nan", "zero", "one"],
        help=(
            "How to label rows whose relation is missing or not yes/possibly/no. "
            "Default: nan, so they are unlabeled for prevalence calibration."
        ),
    )
    parser.add_argument(
        "--positive-rate",
        type=float,
        default=None,
        help=(
            "Assumed positive prevalence passed to prevalence_calibrated_logistic.py. "
            "If omitted, the logistic script uses the labeled positive rate."
        ),
    )
    parser.add_argument("--top-pi-label", action="store_true", help="Pass --top-pi-label to prevalence_calibrated_logistic.py.")
    parser.add_argument("--make-labels-only", action="store_true", help="Only create *_addlabels.csv; do not run logistic regression.")
    parser.add_argument("--dry-run", action="store_true", help="Record commands without running them.")
    parser.add_argument(
        "--summary-csv",
        default=None,
        help="Path to write summary CSV. Default: <root>/evaluation_summary.csv",
    )
    parser.add_argument(
        "--extra-args",
        nargs=argparse.REMAINDER,
        default=[],
        help=(
            "Additional arguments passed to prevalence_calibrated_logistic.py. "
            "Put this option last. Example: --extra-args --use-only-covariates --C 1.0"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    root = Path(args.root)
    logistic_script = Path(args.logistic_script)
    if not root.exists():
        raise FileNotFoundError(f"Root directory not found: {root}")

    if not args.make_labels_only and not logistic_script.exists():
        raise FileNotFoundError(
            f"Logistic script not found: {logistic_script}. "
            "Use --logistic-script to specify prevalence_calibrated_logistic.py."
        )

    csv_files = discover_original_csv_files(root)
    print(f"Found {len(csv_files)} CSV files with matching *_llmjudge_openai.csv")

    if len(csv_files) == 0:
        return

    for p in csv_files[:5]:
        print(f"  example: {p}")
    if len(csv_files) > 5:
        print(f"  ... and {len(csv_files) - 5} more")

    records = []
    max_workers = max(1, int(args.jobs))

    if max_workers == 1:
        for p in csv_files:
            print(f"[Run] {p}")
            rec = run_one(p, args)
            print(f"[{rec['status']}] {p}")
            records.append(rec)
    else:
        with futures.ProcessPoolExecutor(max_workers=max_workers) as ex:
            future_to_path = {ex.submit(run_one, p, args): p for p in csv_files}
            for fut in futures.as_completed(future_to_path):
                p = future_to_path[fut]
                try:
                    rec = fut.result()
                except Exception as exc:
                    rec = {"csv_file": str(p), "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
                print(f"[{rec.get('status')}] {p}")
                records.append(rec)

    summary_csv = Path(args.summary_csv) if args.summary_csv else root / "evaluation_summary.csv"
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(records)
    sort_cols = [c for c in ["epsilon", "rho", "alpha", "csv_file"] if c in summary.columns]
    if sort_cols:
        summary = summary.sort_values(sort_cols, na_position="last")
    summary.to_csv(summary_csv, index=False)
    print(f"Saved summary: {summary_csv}")

    n_completed = sum(r.get("status") == "completed" for r in records)
    n_failed = sum(r.get("status") == "failed" for r in records)
    n_skipped = sum(str(r.get("status", "")).startswith("skipped") for r in records)
    print(f"completed={n_completed}, failed={n_failed}, skipped={n_skipped}, total={len(records)}")


if __name__ == "__main__":
    main()
